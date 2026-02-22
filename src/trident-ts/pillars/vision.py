from torch import nn
from trident_wm.constants import SEQ_LEN
import torch
from einops import rearrange

class Vision(nn.Module):
    def __init__(self, out_dims: int = 256) -> None:
        super().__init__()
        self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
        for param in self.backbone.parameters():
            param.requires_grad = False
            
        self.linear = nn.Sequential(
            nn.Linear(384, out_features=out_dims),
            nn.LayerNorm(out_dims)
        )
    def forward(self, x: torch.Tensor)->torch.Tensor:
        input_flat = rearrange(x, 'b s c h w -> (b s) c h w')
        with torch.no_grad():
            dino_latent_space = self.backbone(input_flat)
        latent_space = self.linear(dino_latent_space)
        latent = rearrange(latent_space, '(b s) v -> b s v', s=SEQ_LEN)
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
    def __init__(
        self, 
        vision_stream,  
        esn_stream,      
        latent_dim=512,
        dropout=0.1
    ):
        super().__init__()
        
        self.vision_stream = vision_stream
        self.esn_stream = esn_stream
        
        vision_out_dim = self.vision_stream.embed_dim
        esn_out_dim = self.esn_stream.res_dim
        
        self.proj_vision = nn.Sequential(
            nn.Linear(vision_out_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU()
        )
        
        self.proj_esn = nn.Sequential(
            nn.Linear(esn_out_dim, latent_dim),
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
        
        with torch.no_grad():
            z_v_raw = self.vision_stream(image) 
        
        z_e_raw = self.esn_stream(time_series)
        
        z_v = self.proj_vision(z_v_raw)
        z_e = self.proj_esn(z_e_raw)
        
        combined, _ = pack([z_v, z_e], 'b *')
        
        return self.fusion_head(combined)
