import torch
import wandb
import lightning as L
import torch.nn as nn
from torch.nn import functional as F
from einops import rearrange, asnumpy

class WorldSystem(L.LightningModule):
    def __init__(self, encoder, memory, decoder, quantiles=[0.25, 0.5, 0.75], lr=1e-4):
        super().__init__()
        self.save_hyperparameters(ignore=['encoder', 'memory', 'decoder'])
        
        self.encoder = encoder  # DualStreamEncoder (Vision + ESN)
        self.memory = memory    # Mamba
        self.decoder = decoder  # QuantileDecoder
        
        self.lr = lr
        self.register_buffer('quantiles', torch.tensor(quantiles))

    def _pinball_loss(self, y_hat, y):
        """
        y_hat: (batch, seq, dim, num_quantiles)
        y: (batch, seq, dim)
        """
        y = rearrange(y, 'b s d -> b s d 1')
        error = y - y_hat
        loss = torch.max(self.quantiles * error, (self.quantiles - 1) * error)
        return loss.mean()

    def _common_step(self, batch):
        # images: (B, S, C, H, W) | numerical: (B, S, D_in)
        images = batch["observation.image"]
        numerical = batch["observation.numerical"]
        
        # 1. Encode full sequence into Latent Space
        # Flatten batch and sequence for the DualStreamEncoder
        b, s, c, h, w = images.shape
        z = self.encoder(
            rearrange(images, 'b s c h w -> (b s) c h w'),
            rearrange(numerical, 'b s d -> (b s) 1 d') # ESN sees local step
        )
        z = rearrange(z, '(b s) d -> b s d', b=b, s=s)

        # 2. Setup Teacher Forcing for World Modeling
        # Predict t+1 using state at t
        z_input = z[:, :-1, :]
        z_target = z[:, 1:, :].detach()
        
        # target_phys: The actual ERA5 variables we want to predict (e.g. Temperature)
        # Assuming we predict the numerical variables at t+1
        target_phys = numerical[:, 1:, :] 

        # 3. Memory & Decoder Forward
        h = self.memory(z_input)         # Mamba reasoning
        y_hat = self.decoder(h)          # Quantile predictions (B, S-1, D, Q)

        # 4. Latent Loss (MSE) + Physical Loss (Pinball/Quantile)
        # We use a projection or MLP to compare h to z_target if dims differ, 
        # but here we assume Mamba preserves latent_dim.
        loss_latent = F.mse_loss(h, z_target)
        loss_quantile = self._pinball_loss(y_hat, target_phys)
        
        return loss_latent, loss_quantile, images, y_hat

    def training_step(self, batch, batch_idx):
        l_lat, l_quant, _, _ = self._common_step(batch)
        total_loss = l_lat + l_quant
        
        self.log("train/total", total_loss, prog_bar=True)
        self.log("train/latent", l_lat)
        self.log("train/quantile", l_quant)
        return total_loss

    def validation_step(self, batch, batch_idx):
        l_lat, l_quant, images, y_hat = self._common_step(batch)
        self.log("val/quantile_loss", l_quant, prog_bar=True)
        
        if batch_idx == 0 and self.logger:
            self._log_climate_plots(images, y_hat)

    def _log_climate_plots(self, images, y_hat):
        """
        Specialized logging for Climate Quantiles.
        Shows the median prediction (Q=0.5) and the uncertainty spread.
        """
        # Take the median (assuming q=0.5 is index 1 of [0.25, 0.5, 0.75])
        median_pred = y_hat[0, :, :, 1].detach().cpu() 
        
        # Log numerical predictions as a table or custom plot in W&B
        # For Climate World Models, we often log the "Imagined" latent trajectory
        self.logger.experiment.log({
            "val/median_sample": wandb.Histogram(asnumpy(median_pred))
        })

    def configure_optimizers(self):
        # This is key: Only trains Projections, Mamba, and Decoder.
        # Vision and ESN stay frozen.
        trainable_params = [p for p in self.parameters() if p.requires_grad]
        return torch.optim.AdamW(trainable_params, lr=self.lr, weight_decay=1e-5)
