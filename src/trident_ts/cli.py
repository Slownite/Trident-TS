import os
import sys

# BOOTSTRAP: Add the 'src' directory to sys.path before any local imports
# This fixes the ModuleNotFoundError immediately
root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../"))
if root_path not in sys.path:
    sys.path.insert(0, root_path)

import click
import torch
import lightning as L
from omegaconf import OmegaConf
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import ModelSummary
from einops import rearrange

# Now these imports will work
from trident_ts.pillars.vision import DualStreamEncoder, EchoStateNetwork, Vision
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
    """Pre-calculate WeatherBench 2 stats (Mean/Std)"""
    cfg = OmegaConf.load(config)
    click.secho(f"📊 Analyzing WB2 dataset: {cfg.data.train_url}", fg="cyan")
    stats = calculate_wb2_stats(cfg.data.train_url, cfg.data.variables)
    torch.save(stats, "wb2_stats.pt")
    click.secho(f"✅ Statistics saved to wb2_stats.pt", fg="green")

@main.command()
@click.option('--config', type=click.Path(exists=True), required=True)
@click.option('--device', default="cpu", help="Override accelerator (cpu/gpu)")
@click.option('--debug', is_flag=True, default=True, help="Force CPU smoke test")
def train(config, device, debug):
    """Train the World Model"""
    torch.set_float32_matmul_precision('high')
    cfg = OmegaConf.load(config)
    
    # Force offline for quick interview demos
    if debug:
        os.environ["WANDB_MODE"] = "offline"

    # Load stats
    if not os.path.exists("wb2_stats.pt"):
        click.secho("❌ Run 'trident-ts prepare' first!", fg="red")
        return
    stats = torch.load("wb2_stats.pt")

    # Pillar Assembly
    esn = EchoStateNetwork(
        input_dim=len(cfg.data.variables),
        res_dim=cfg.model.esn_res_dim
    )
    vision_backbone = Vision(out_dims=cfg.model.latent_dim)
    vision = DualStreamEncoder(vision_stream=vision_backbone, esn_stream=esn, latent_dim=cfg.model.latent_dim)
    memory = MambaMemory(latent_dim=cfg.model.latent_dim, num_layers=cfg.model.num_layers)
    decoder = QuantileDecoder(latent_dim=cfg.model.latent_dim, output_dim=len(cfg.data.variables))

    system = WorldSystem(vision=vision, memory=memory, decoder=decoder, lr=cfg.model.lr)
    dm = WeatherWorldDataModule(
        train_url=cfg.data.train_url, 
        variables=cfg.data.variables, 
        stats=stats, 
        batch_size=2 if debug else cfg.data.batch_size
    )

    trainer = L.Trainer(
        accelerator="cpu" if debug else device,
        fast_dev_run=1 if debug else False,
        callbacks=[ModelSummary(max_depth=-1)]
    )
    trainer.fit(system, datamodule=dm)

if __name__ == "__main__":
    main()
