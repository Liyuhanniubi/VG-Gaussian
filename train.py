# coding: utf-8
"""Training entry point — baseline cone-beam CT Gaussian reconstruction framework.

Pipeline: FDK-based random initialization -> projection rendering ->
L1 + DSSIM image loss + plain 3-D TV -> standard densification/pruning.
"""
import os
import os.path as osp
import sys
import time
from random import randint

import hydra
import numpy as np
import yaml
import torch
from tqdm import tqdm
from fused_ssim import fused_ssim
import tigre

sys.path.append("./")
from fact_gs import rasterize_proj, voxelize_vol
from fact_gs.r2_gaussian.dataset import SceneRecon
from fact_gs.r2_gaussian.gaussian import GaussianModel, initialize_gaussian_from_proj
from fact_gs.r2_gaussian.utils.image_utils import metric_proj, metric_proj_weighted, metric_vol
from fact_gs.r2_gaussian.utils.loss_utils import l1_loss, tv_3d_loss
from fact_gs.utils.vol_utils import save_volume


def _yml(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False)


@hydra.main(config_path="config", config_name="default_recon.yaml", version_base=None)
def main(config):
    model_args, optim_args, eval_args = config.model, config.optim, config.eval
    torch.backends.cudnn.benchmark = True
    os.makedirs(model_args.model_path, exist_ok=True)
    scene = SceneRecon(model_args, shuffle=False)
    scanner_cfg, bbox = scene.scanner_cfg, scene.bbox
    volume_to_world = max(scanner_cfg["sVoxel"])
    scale_bound = None
    if model_args.scale_min > 0 and model_args.scale_max > 0:
        scale_bound = np.array([model_args.scale_min, model_args.scale_max]) * volume_to_world

    def voxelize_full(pc):
        return voxelize_vol(pc, scanner_cfg["offOrigin"], scanner_cfg["nVoxel"], scanner_cfg["sVoxel"])

    max_scale = optim_args.max_scale * volume_to_world if optim_args.max_scale else None
    densify_scale_threshold = (optim_args.densify_scale_threshold * volume_to_world
                               if optim_args.densify_scale_threshold else None)
    tv_vol_size = int(optim_args.tv_vol_size)
    tv_vol_nVoxel = torch.tensor([tv_vol_size] * 3)
    tv_vol_sVoxel = torch.tensor(scanner_cfg["dVoxel"]) * tv_vol_nVoxel
    tv_reduction = 3 * (tv_vol_size - 1) * tv_vol_size ** 2

    gaussians = GaussianModel(scale_bound)
    seed = int(getattr(model_args, "seed", 0))
    if seed > 0:
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    initialize_gaussian_from_proj(gaussians, model_args, optim_args, scene)
    scene.gaussians = gaussians
    gaussians.training_setup(optim_args)
    n_init = gaussians.get_xyz.shape[0]
    max_num_gaussians = (int(n_init * optim_args.max_num_gaussians)
                         if optim_args.max_num_gaussians is not None else None)
    step_total = int(optim_args.steps)
    densify_until = int(optim_args.densify_until_step_percent * step_total)

    def evaluate(step, elapsed):
        with torch.no_grad():
            out = {}
            for name, cams in (("render_train", scene.getTrainCameras()),
                               ("render_test", scene.getTestCameras())):
                if not cams:
                    continue
                images, gts = [], []
                for cam in cams:
                    images.append(rasterize_proj(cam, gaussians)["render"])
                    gts.append(cam.original_image.to("cuda"))
                images = torch.concat(images, 0).permute(1, 2, 0)
                gts = torch.concat(gts, 0).permute(1, 2, 0)
                p2, _ = metric_proj(gts, images, "psnr")
                s2, _ = metric_proj(gts, images, "ssim")
                pc, _ = metric_proj_weighted(gts, images, "psnr")
                out[name] = dict(psnr_2d=float(p2), ssim_2d=float(s2), psnr_2d_center=float(pc))
            vol_pred = voxelize_full(gaussians)["vol"]
            p3, _ = metric_vol(scene.vol_gt, vol_pred, "psnr")
            s3, _ = metric_vol(scene.vol_gt, vol_pred, "ssim")
            out.update(psnr_3d=float(p3), ssim_3d=float(s3.item()), step=step)
        sub = osp.join(scene.model_path, "eval", f"step_{step:06d}")
        os.makedirs(sub, exist_ok=True)
        _yml(osp.join(sub, "eval3d.yml"), dict(psnr_3d=out["psnr_3d"], ssim_3d=out["ssim_3d"]))
        for name in ("render_train", "render_test"):
            if name in out:
                _yml(osp.join(sub, f"eval2d_{name}.yml"), out[name])
        _yml(osp.join(sub, "time.yml"),
             dict(training_time_seconds=float(elapsed), eval_and_save_time_seconds=0.0))
        if eval_args.visualize_at_eval:
            save_volume(vol_pred, osp.join(sub, "vol_pred.tiff"), save_preview=True, save_volume=True)
        return out

    viewpoint_stack, training_time, result = [], 0.0, None
    for step in tqdm(range(step_total + 1), desc="Train"):
        t0 = time.perf_counter()
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))
        render_pkg = rasterize_proj(cam, gaussians)
        image, gt_image = render_pkg["render"], cam.original_image.cuda()
        loss = l1_loss(image, gt_image)
        if optim_args.lambda_dssim > 0:
            loss = loss + optim_args.lambda_dssim * (1.0 - fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0)))
        if optim_args.lambda_tv > 0:
            center = (bbox[0] + tv_vol_sVoxel / 2) + (bbox[1] - tv_vol_sVoxel - bbox[0]) * torch.rand(3)
            vol_patch = voxelize_vol(gaussians, center, tv_vol_nVoxel, tv_vol_sVoxel)["vol"]
            loss = loss + optim_args.lambda_tv * tv_3d_loss(vol_patch, reduction_value=tv_reduction)
        loss.backward()
        with torch.no_grad():
            vis = render_pkg["visibility_filter"]
            gaussians.max_radii2D[vis] = torch.max(gaussians.max_radii2D[vis], render_pkg["radii"][vis])
            gaussians.add_densification_stats(render_pkg["viewspace_points"], vis)
            if optim_args.densify_gaussians and step < densify_until and step > optim_args.densify_from_step and step % optim_args.densification_interval == 0:
                gaussians.densify_and_prune(optim_args.densify_grad_threshold, optim_args.density_min_threshold,
                    optim_args.max_screen_size, max_scale, max_num_gaussians, densify_scale_threshold, bbox, step=step)
            if step < step_total:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
                gaussians.update_learning_rate(step)
        training_time += time.perf_counter() - t0
        if eval_args.eval_in_training and (step == 0 or (eval_args.every_n_steps and step % eval_args.every_n_steps == 0) or step == step_total):
            result = evaluate(step, training_time)

    ckpt = osp.join(scene.model_path, "point_cloud", f"step_{step_total:06d}")
    os.makedirs(ckpt, exist_ok=True)
    gaussians.save_ply(osp.join(ckpt, "point_cloud.pickle"))
    with torch.no_grad():
        vol_pred = voxelize_full(gaussians)["vol"]
        np.save(osp.join(ckpt, "vol_pred.npy"), vol_pred.detach().cpu().numpy())
    print("[done] %d Gaussians, 3D PSNR %.3f, SSIM %.4f (%.1f min)" %
          (gaussians.get_xyz.shape[0], result["psnr_3d"], result["ssim_3d"], training_time / 60.0))


if __name__ == "__main__":
    main()
