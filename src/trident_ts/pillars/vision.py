from torch import nn
from trident_ts.constants import SEQ_LEN
import torch
from einops import rearrange, pack, repeat

class Vision(nn.Module):
    def __init__(self, out_dims: int = 256) -> None:
        super().__init__()
        # Load DINOv2 ViT-S/14
        self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
        
        # Freeze backbone parameters for efficient transfer learning
        for param in self.backbone.parameters():
            param.requires_grad = False
            
        # Expose the embedding dimension for the DualStreamEncoder
        self.embed_dim = out_dims
            
        self.linear = nn.Sequential(
            nn.Linear(384, out_dims),
            nn.LayerNorm(out_dims),
            nn.GELU()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [batch, seq_len, channels, height, width]
        b, s, c, h, w = x.shape
        
        # Flatten sequence into batch for ViT processing
        input_flat = rearrange(x, 'b s c h w -> (b s) c h w')
        
        with torch.no_grad():
            # DINOv2 returns the [CLS] token by default
            dino_features = self.backbone(input_flat)
        
        # Project to latent space
        latent_space = self.linear(dino_features)
        
        # Restore sequence dimension: [batch, seq_len, out_dims]
        # We use dynamic shaping instead of the SEQ_LEN constant for flexibility
        latent = rearrange(latent_space, '(b s) v -> b s v', b=b, s=s)
        return latent

class EchoStateNetwork(nn.Module):
    def __init__(self, input_dim, res_dim, spectral_radius=0.95, sparsity=0.1, leaking_rate=0.3):
        super().__init__()
        self.res_dim = res_dim
        self.leaking_rate = leaking_rate

        self.W_in = nn.Linear(input_dim, res_dim, bias=False)
        self.W_res = nn.Linear(res_dim, res_dim, bias=False)
        
        self._initialize_reservoir(spectral_radius, sparsity)
        
        for param in self.parameters():
            param.requires_grad = False

    def _initialize_reservoir(self, spectral_radius, sparsity):
        with torch.no_grad():
            nn.init.uniform_(self.W_in.weight, -0.1, 0.1)
            nn.init.normal_(self.W_res.weight, std=1.0)
            
            mask = torch.rand(self.W_res.weight.shape) > sparsity
            self.W_res.weight[mask] = 0.0
            
            vals = torch.linalg.eigvals(self.W_res.weight)
            self.W_res.weight.data *= (spectral_radius / torch.max(torch.abs(vals)))

    def forward(self, x, h=None):

        u_sequence = rearrange(x, 'b s d -> s b d')
        
        if h is None:
            h = torch.zeros(x.shape[0], self.res_dim, device=x.device)

        for u_t in u_sequence:
            combined_input = self.W_in(u_t) + self.W_res(h)
            h = (1 - self.leaking_rate) * h + self.leaking_rate * torch.tanh(combined_input)
            
        return h 
        

class DualStreamEncoder(nn.Module):
    def __init__(self, vision_stream, esn_stream, latent_dim=512, dropout=0.1):
        super().__init__()
        self.vision_stream = vision_stream
        self.esn_stream = esn_stream
        
        # Pull dimensions directly from the sub-modules
        vision_in_dim = self.vision_stream.embed_dim
        esn_in_dim = self.esn_stream.res_dim
        
        self.proj_vision = nn.Sequential(
            nn.Linear(vision_in_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU()
        )
        
        self.proj_esn = nn.Sequential(
            nn.Linear(esn_in_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU()
        )
        
        self.fusion_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(latent_dim * 2, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim)
        )

    def forward(self, image, time_series):
        # image: [B, S, C, H, W], time_series: [B, S, D_in]
        
        # 1. Get Vision Features: [B, S, latent_dim]
        z_v_seq = self.vision_stream(image) 
        z_v = self.proj_vision(z_v_seq)
        
        # 2. Get ESN Features: [B, res_dim]
        # ESN processes the sequence and returns the final reservoir state
        z_e_raw = self.esn_stream(time_series)
        z_e = self.proj_esn(z_e_raw) # [B, latent_dim]
        
        # 3. Temporal Pooling of Vision: [B, latent_dim]
        # We mean-pool across the sequence to create a single spatial-temporal vector
        z_v_pooled = z_v.mean(dim=1) 
        
        # 4. Concatenate and Fuse
        combined, _ = pack([z_v_pooled, z_e], 'b *')
        
        return self.fusion_head(combined) # Final shape: [B, latent_dim]
