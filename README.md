# VG-Gaussian — partial code release

**Release status: partial baseline framework only.** This repository is an initial, deliberately limited code release associated with the VG-Gaussian research project. It is not the complete implementation of the proposed method and does not, by itself, reproduce the results reported in the manuscript.

**Author:** Qinyang Liang  
**Affiliation:** School of Information and Communication Engineering, North University of China, Taiyuan, China

## What is included

- A basic radiative-Gaussian CT reconstruction framework.
- Projection rasterization and volume voxelization interfaces.
- Ram-Lak FDK initialization followed by uniform sampling from the positive reconstruction support.
- A baseline training loop using L1 and DSSIM image losses with conventional patch-based 3-D TV.
- Standard gradient-based Gaussian cloning/splitting and pruning.
- Configuration files and utility scripts for preparing a user-supplied scene.

## What is not included

The method-specific components that constitute the main contribution are **not included** in this release:

- MCS initialization;
- GEE-TV regularization;
- BGM graph regularization;
- DGG growth/densification logic.

This release also does not include projection datasets, reference volumes, reconstruction results, pretrained checkpoints, or the source code for the required compiled CUDA extensions. The code should therefore be treated as a framework/scaffold for inspection, not as a complete VG-Gaussian implementation or a turnkey reproduction package.

The repository may be extended in later commits with additional components when they are cleared for public release. The presence of future updates should not be assumed until they are published.

## Environment

The configuration files target Python 3.10 and a PyTorch/CUDA environment. A suggested base environment is provided in `environment.yml`; the Python dependencies listed in `requirements.txt` can be installed with:

```bash
pip install -r requirements.txt
```

The following components must be installed and built separately; they are not included in this repository:

- TIGRE (CT geometry and FDK reconstruction);
- `simple_knn`;
- the differentiable CT projection rasterizer (`gs_ct_rasterizer`);
- the differentiable voxelizer (`gs_voxelizer`);
- the fused 3-D TV extension (`fused_3d_tv`);
- `fused_ssim`.

Their versions, build procedures, CUDA compatibility, and licenses must be checked against the respective upstream projects. A clean-environment installation and end-to-end smoke test have not yet been certified for this partial release.

## User-supplied data format

No dataset is redistributed here. To use `tools/npy_to_pickle.py`, provide a scene directory containing:

| File | Expected content |
|---|---|
| `meta.json` | Scanner and voxel geometry metadata |
| `proj_train.npy` | Training projections, shaped `(N, H, W)` |
| `angles.npy` | Projection angles, shaped `(N,)` |
| `vol_gt.npy` | Reference volume used for evaluation |

The conversion helper mirrors the supplied training views into the validation split; it does not create an independent held-out test set. Use a separate evaluation protocol if held-out-view performance is required.

Convert the scene directory to the pickle format expected by the loader:

```bash
python tools/npy_to_pickle.py /path/to/your_scene
```

Then start the baseline training entry point:

```bash
python train.py \
  model.data_source_path=/path/to/your_scene/your_scene.pickle \
  model.model_path=outputs/your_scene
```

The command requires the external packages and compiled extensions listed above. It is not expected to run from this repository alone.

## Repository layout

```text
train.py                     baseline training entry point
config/                      model and optimization defaults
fact_gs/
  rasterize.py                projection rendering interface
  voxelize.py                 volume voxelization interface
  r2_gaussian/                R²-Gaussian-derived components and license
  utils/                      volume and profiling utilities
tools/                        user-supplied data conversion helper
LICENSES.md                   licensing and attribution summary
```

## Attribution

This framework incorporates or adapts code from R²-Gaussian and Inria Gaussian Splatting. The relevant license and attribution notices are retained in `fact_gs/r2_gaussian/LICENSE.md`. Please cite the upstream projects when using their code, in addition to citing the VG-Gaussian paper when its public preprint record becomes available.

## Citation

The arXiv identifier and BibTeX entry will be added after the preprint is publicly announced.

## Contact

For questions about this partial release, please open a GitHub issue or contact the corresponding author through the contact information supplied with the paper.
