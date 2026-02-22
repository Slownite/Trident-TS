import torch
import torch.nn as nn
from einops import rearrange

class QuantileDecoder(nn.Module):
    def __init__(
        self, 
        latent_dim, 
        output_dim, 
        quantiles=[0.25, 0.50, 0.95]
    ):
        super().__init__()
        self.quantiles = torch.tensor(quantiles)
        self.num_quantiles = len(quantiles)
        self.output_dim = output_dim

        self.decoder_net = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, output_dim * self.num_quantiles)
        )

    def forward(self, mamba_hidden_states):
        raw_output = self.decoder_net(mamba_hidden_states)
        preds = rearrange(
            raw_output, 
            'b s (d q) -> b s d q', 
            d=self.output_dim, 
            q=self.num_quantiles
        )
        return preds

