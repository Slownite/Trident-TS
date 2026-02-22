from mamba_ssm import Mamba # Assumes the official mamba-ssm package
from torch import nn
from einops import rearrange

class MambaMemory(nn.Module):
    def __init__(self, latent_dim, num_layers=2, d_state=16, d_conv=4, expand=2):
        super().__init__()
        
        self.layers = nn.ModuleList([
            Mamba(
                d_model=latent_dim,  
                d_state=d_state,     
                d_conv=d_conv,       
                expand=expand        
            ) for _ in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(latent_dim)

    def forward(self, z_seq):
        x = z_seq
        for layer in self.layers:
            x = layer(x) + x 
            
        return self.norm(x)
