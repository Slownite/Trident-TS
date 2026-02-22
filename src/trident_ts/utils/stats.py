import numpy as np
import xarray as xr
def calculate_wb2_stats(zarr_path, variables):
    ds = xr.open_zarr(zarr_path).isel(time=slice(0, 500)) # Sample first 500 steps
    stats = {'mean': [], 'std': [], 'spatial_mean': {}, 'spatial_std': {}}
    
    for v in variables:
        # Scalar stats for ESN
        data = ds[v].mean(dim=['latitude', 'longitude']).values
        stats['mean'].append(data.mean())
        stats['std'].append(data.std())
        
        # Spatial stats for DINOv2
        stats['spatial_mean'][v] = ds[v].values.mean()
        stats['spatial_std'][v] = ds[v].values.std()
        
    stats['mean'] = np.array(stats['mean'])
    stats['std'] = np.array(stats['std'])
    return stats
