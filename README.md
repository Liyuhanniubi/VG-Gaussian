# VG-Gaussian — partial code and results release

**Release status: partial baseline framework + selected 25-view results.** This repository is an initial, deliberately limited public release associated with the VG-Gaussian research project. It is not the complete implementation of the proposed method and does not, by itself, reproduce the results reported in the manuscript.

**Author:** Qinyang Liang  
**Affiliation:** School of Information and Communication Engineering, North University of China, Taiyuan, China

## Code availability

### Included

- A basic radiative-Gaussian CT reconstruction framework.
- Projection rasterization and volume voxelization interfaces.
- FDK initialization followed by uniform sampling from positive reconstruction support.
- A baseline training loop using L1 and DSSIM image losses with conventional patch-based 3-D TV.
- Standard gradient-based Gaussian densification and pruning.
- Configuration files and a utility script for preparing user-supplied scenes.

### Not included

The method-specific components that constitute the main contribution are **not included** in this release:

- MCS initialization;
- GEE-TV regularization;
- BGM graph regularization;
- DGG growth/densification logic.

This release also does not include projection datasets, reference volumes, full-resolution per-scene reconstruction arrays, Gaussian checkpoints, or the source code for required compiled CUDA extensions. Treat the code as a framework/scaffold for inspection, not as a complete VG-Gaussian implementation or a turnkey reproduction package.

The repository may be extended in later commits with additional components when they are cleared for public release. Future updates should not be assumed until published.

## Selected 25-view results

Selected qualitative comparisons and reported metrics are provided in [results/25-view](results/25-view/README.md).

The results folder includes:
- full-volume PSNR / SSIM summary metrics for 15 synthetic X-3D scenes and three measured FIPS scans;
- FIPS view-count results at 10, 15, 20, and 25 views;
- per-scene 2-D slice PSNR values extracted from embedded comparison-figure tiles;
- qualitative comparison figures for representative synthetic and measured scenes (image assets are being added separately).

**Evaluation note:** FIPS does not provide physical ground-truth volumes for this experiment. Full-view FDK reconstructions are used as pseudo-reference volumes and should not be interpreted as error-free physical ground truth. Full-volume metrics and slice-level metrics have different evaluation scopes.

The results release does not redistribute raw projection data, reference volumes, or full-resolution reconstruction arrays. Comparison methods and datasets retain their own attribution and licensing terms.

## Environment

The configuration files target Python 3.10 and a PyTorch/CUDA environment. A suggested base environment is provided in environment.yml; install the Python dependencies listed in requirements.txt with:

```bash
pip install -r requirements.txt
```

The following components must be installed and built separately; they are not included in this repository:

- TIGRE (CT geometry and FDK reconstruction);
- simple_knn;
- the differentiable CT projection rasterizer (gs_ct_rasterizer);
- the differentiable voxelizer (gs_voxelizer);
- the fused 3-D TV extension (fused_3d_tv);
- fused_ssim.

Their versions, build procedures, CUDA compatibility, and licenses must be checked against the respective upstream projects. A clean-environment installation and end-to-end smoke test have not yet been certified for this partial release.

## User-supplied data format

No dataset is redistributed here. To use tools/npy_to_pickle.py, provide a scene directory containing:

| File | Expected content |
|---|---|
| meta.json | Scanner and voxel geometry metadata |
| proj_train.npy | Training projections, shaped (N, H, W) |
| angles.npy | Projection angles, shaped (N,) |
| vol_gt.npy | Reference volume used for evaluation |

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
results/25-view/              selected figures and reported metrics
tools/                        user-supplied data conversion helper
LICENSES.md                   licensing and attribution summary
```

## Attribution and licensing

This framework incorporates or adapts code from R²-Gaussian and Inria Gaussian Splatting. The relevant license and attribution notices are retained in fact_gs/r2_gaussian/LICENSE.md and summarized in LICENSES.md. Please cite the upstream projects when using their code, in addition to citing VG-Gaussian when its preprint record becomes available.

The root of this repository does not grant a blanket MIT license for all code or assets. See the component-specific licensing notes before reuse or redistribution.

## Citation

The arXiv identifier and BibTeX entry will be added after the preprint has actually been submitted and assigned an identifier.

## Contact

For questions about this partial release, please open a GitHub issue or use the contact information supplied with the paper.