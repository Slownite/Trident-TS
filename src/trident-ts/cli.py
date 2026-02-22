import click
import torch
import lightning as L
from omegaconf import OmegaConf
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import ModelSummary
from einops import rearrange
import os

# Pillar imports
from trident_ts.pillars.vision import DualStreamEncoder, EchoStateNetwork
from trident_ts.pillars.memory import MambaMemory
from trident_ts.pillars.controller import QuantileDecoder
from trident_ts.system import WorldSystem
from trident_ts.datamodule import WeatherWorldDataModule 
from trident_ts.utils.stats import calculate_wb2_stats

@click.group()
def main():
    """🔱 trident-TS: World Model Sprint (V-M-D)"""
    pass

@main.command()
@click.option('--config', type=click.Path(exists=True), required=True)
def prepare(config):
    """Pre-calculate WeatherBench 2 stats (Mean/Std) for normalization"""
    cfg = OmegaConf.load(config)
    click.secho(f"📊 Analyzing WB2 dataset: {cfg.data.train_url}", fg="cyan")
    
    # This ensures the ESN reservoir stays within the stable tanh range
    stats = calculate_wb2_stats(cfg.data.train_url, cfg.data.variables)
    
    # Save stats locally so the trainer can load them instantly
    save_path = "wb2_stats.pt"
    torch.save(stats, save_path)
    click.secho(f"✅ Statistics saved to {save_path}", fg="green")

@main.command()
@click.option('--config', type=click.Path(exists=True), required=True)
@click.option('--device', default=None, help="Override accelerator (cpu/gpu)")
@click.option('--debug', is_flag=True, help="Run a quick smoke test on CPU")
def train(config, device, debug):
    """Train the World Model using a YAML configuration"""
    torch.set_float32_matmul_precision('high')
    cfg = OmegaConf.load(config)
    
    accelerator = "cpu" if debug else (device if device else cfg.trainer.get('accelerator', 'auto'))
    if debug:
        click.secho("🛠️ DEBUG MODE: Forcing CPU and Fast Dev Run", fg="yellow")
        os.environ["WANDB_MODE"] = "offline"

    # Load pre-calculated stats
    if not os.path.exists("wb2_stats.pt"):
        click.secho("❌ Error: Statistics not found. Run 'trident-ts prepare' first.", fg="red")
        return
    stats = torch.load("wb2_stats.pt")

    # Pillar Initializations
    esn_stream = EchoStateNetwork(
        input_dim=len(cfg.data.variables),
        res_dim=cfg.model.esn_res_dim,
        spectral_radius=cfg.model.spectral_radius,
        leaking_rate=cfg.model.leaking_rate
    ) #
    
    dino_backbone = torch.hub.load('facebookresearch/dinov2', cfg.model.dino_arch)
    
    vision = DualStreamEncoder(
        vision_stream=dino_backbone,
        esn_stream=esn_stream,
        latent_dim=cfg.model.latent_dim
    ) #
    
    memory = MambaMemory(
        latent_dim=cfg.model.latent_dim, 
        num_layers=cfg.model.num_layers
    ) #
    
    decoder = QuantileDecoder(
        latent_dim=cfg.model.latent_dim,
        output_dim=len(cfg.data.variables),
        quantiles=cfg.model.quantiles
    ) #

    system = WorldSystem(vision=vision, memory=memory, decoder=decoder, lr=cfg.model.lr)
    
    dm = WeatherWorldDataModule(
        train_url=cfg.data.train_url,
        val_url=cfg.data.val_url,
        test_url=cfg.data.test_url,
        variables=cfg.data.variables,
        stats=stats,
        batch_size=cfg.data.batch_size if not debug else 2,
        window_size=cfg.data.window_size
    )

    logger = WandbLogger(project=cfg.wandb.project, name=cfg.wandb.name)

    trainer = L.Trainer(
        logger=logger,
        accelerator=accelerator,
        devices=1,
        fast_dev_run=1 if debug else False,
        callbacks=[ModelSummary(max_depth=-1)]
    )
    
    trainer.fit(system, datamodule=dm)

@main.command()
@click.option('--config', type=click.Path(exists=True), required=True)
def test_shapes(config):
    """Local sanity check for multimodal tensor flow"""
    cfg = OmegaConf.load(config)
    
    esn = EchoStateNetwork(input_dim=len(cfg.data.variables), res_dim=cfg.model.esn_res_dim)
    dino = torch.hub.load('facebookresearch/dinov2', cfg.model.dino_arch)
    vision = DualStreamEncoder(vision_stream=dino, esn_stream=esn, latent_dim=cfg.model.latent_dim)
    memory = MambaMemory(latent_dim=cfg.model.latent_dim)
    decoder = QuantileDecoder(latent_dim=cfg.model.latent_dim, output_dim=len(cfg.data.variables))
    
    dummy_img = torch.randn(1, 5, 3, 224, 224)
    dummy_num = torch.randn(1, 5, len(cfg.data.variables))
    
    with torch.no_grad():
        z = vision(
            rearrange(dummy_img, 'b s c h w -> (b s) c h w'),
            rearrange(dummy_num, 'b s d -> (b s) 1 d')
        )
        h = memory(z.unsqueeze(0))
        y_q = decoder(h)
        click.echo(f"✅ Shapes valid: {y_q.shape}")

if __name__ == "__main__":
    main()
