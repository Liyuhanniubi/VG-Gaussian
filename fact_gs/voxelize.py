import sys
import torch
from gs_voxelizer import voxelize, optim_to_render
sys.path.append("./")
from fact_gs.r2_gaussian.gaussian import GaussianModel


def _as_tuple(value, cast_fn=float):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().tolist()
    elif hasattr(value, "tolist") and not isinstance(value, (list, tuple)):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return tuple(cast_fn(v) for v in value)
    return (cast_fn(value),)


def voxelize_vol(pc: GaussianModel, vol_center_pos, vol_size_voxel, vol_size_world,
                 density=None, scaling=None, dim_order="zyx", get_pos_radii_buffer_for_grad=False):
    """Rasterize Gaussians into a dense 3D voxel grid."""
    _scaling = pc.get_scaling if scaling is None else scaling
    _density = pc.get_density if density is None else density
    vol_size_voxel_tuple = _as_tuple(vol_size_voxel, int)[::-1]
    vol_size_world_tuple = _as_tuple(vol_size_world, float)[::-1]
    vol_center_pos_tuple = _as_tuple(vol_center_pos, float)[::-1]
    if get_pos_radii_buffer_for_grad:
        pos_radii_buffer = torch.zeros((pc.get_xyz.shape[0], 4), dtype=pc.get_xyz.dtype,
            requires_grad=True, device="cuda").contiguous()
    else:
        pos_radii_buffer = None
    pos3d_viz_radii, conics, tile_min, tile_max, num_tiles_hit = optim_to_render.optim_to_render(
        pc.get_xyz, _scaling, pc.get_rotation, _density, vol_size_voxel_tuple,
        vol_size_world_tuple, vol_center_pos_tuple, pos_radii_buffer)
    if pos3d_viz_radii.requires_grad:
        pos3d_viz_radii.retain_grad()
    vol_pred = voxelize.voxelize_gaussians(pos3d_viz_radii, conics, _density,
        vol_size_voxel_tuple, tile_min, tile_max, num_tiles_hit, use_per_gaussian_backward=True)
    if dim_order == "zyx":
        vol_pred = torch.permute(vol_pred, (2, 1, 0, 3))
    elif dim_order != "xyz":
        raise ValueError("Unsupported dimension order!")
    return {"vol": vol_pred.squeeze(), "visibility_filter": pos3d_viz_radii[:, 3] > 0,
            "volspace_points": pos3d_viz_radii, "radii": pos3d_viz_radii[:, 3], "conics": conics}
