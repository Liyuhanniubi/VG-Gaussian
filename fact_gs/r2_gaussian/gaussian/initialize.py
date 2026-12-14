# coding: utf-8
"""Uniform FDK-support initialization for the baseline framework; not MCS."""
import copy
import os
import os.path as osp
import numpy as np
from fact_gs.r2_gaussian.utils.ct_utils import get_geometry_tigre, recon_volume
from fact_gs.r2_gaussian.utils.general_utils import t2a


def initialize_gaussian_from_proj(gaussians, model_args, optim_args, scene):
    mode = str(getattr(model_args, "init_mode", "uniform")).lower()
    if mode != "uniform":
        raise ValueError("init_mode must be 'uniform' in this framework (got '%s')" % mode)
    n_points = int(model_args.num_gaussians)
    train_cameras = scene.getTrainCameras()
    projs = np.concatenate([t2a(cam.original_image) for cam in train_cameras], axis=0)
    angles = np.stack([t2a(cam.angle) for cam in train_cameras], axis=0)
    cfg = scene.scanner_cfg
    geo = get_geometry_tigre(cfg)
    vol = recon_volume(projs, angles, copy.deepcopy(geo), recon_method="fdk", fdk_filter="ram_lak")
    off = np.asarray(cfg["offOrigin"], dtype=np.float64)
    dVox = np.asarray(cfg["dVoxel"], dtype=np.float64)
    sVox = np.asarray(cfg["sVoxel"], dtype=np.float64)
    idx = np.argwhere(vol > 0)
    if len(idx) < n_points:
        idx = np.argwhere(vol >= 0)
    assert len(idx) >= n_points, "not enough support voxels (%d) for %d centres" % (len(idx), n_points)
    picked = idx[np.random.choice(len(idx), n_points, replace=False)]
    positions = picked * dVox - sVox / 2.0 + off
    densities = vol[picked[:, 0], picked[:, 1], picked[:, 2]] * float(model_args.density_rescale) * 0.25
    print("[init] uniform sampling: %d centres from %d support voxels (%.1f%% of the grid)" %
          (n_points, len(idx), 100.0 * len(idx) / vol.size))
    gaussians.create_from_pcd(positions, densities[:, None], 1.0)


def initialize_gaussian(gaussians, model_args, loaded_step=None):
    if loaded_step is None:
        raise ValueError("pass loaded_step (use -1 for the largest saved step)")
    root = osp.join(model_args.model_path, "point_cloud")
    if loaded_step == -1:
        steps = [int(d.split("_")[-1]) for d in os.listdir(root)
                 if d.startswith("step_") and d.split("_")[-1].isdigit()]
        loaded_step = max(steps)
    path = osp.join(root, f"step_{loaded_step}", "point_cloud.pickle")
    gaussians.load_ply(path)
    print("Loading trained model at step {}".format(loaded_step))
    return loaded_step
