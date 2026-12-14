# 25-view reconstruction results

This folder contains selected quantitative results and figure-derived metrics reported in the current VG-Gaussian manuscript (source: `VG-Gaussian(4).docx`).

## Protocol

- 25 uniformly sampled cone-beam views over 360°.
- 15 synthetic X-3D scenes across human-organ (HO), biological-sample (BS), and artificial-object (AO) groups.
- Three measured FIPS scans: Walnut, Pine, and Seashell.
- Volume resolution: 256 × 256 × 256.
- Projection crop: 512 × 512 (synthetic) and 560 × 560 (measured).
- VG-Gaussian main runs: 20,000 iterations.

## Available in this repository

- `volumetric_psnr_25view.svg`: vector chart of full-volume PSNR means for X-3D and FIPS.
- `volumetric_metrics_25view.csv`: aggregate full-volume PSNR / SSIM values by synthetic category and FIPS mean, transcribed from Table 2.
- `fips_view_count_metrics.csv`: FIPS results for 10, 15, 20, and 25 views, transcribed from Table 3.
- `x3d_slice_psnr_from_embedded_figure_tiles.csv`: per-scene 2-D slice PSNR values extracted from embedded 8-bit grayscale comparison tiles. These are slice-level metrics, not full-volume metrics.

## Qualitative figure assets

The high-resolution comparison figures are included in the companion archive `VG-Gaussian_25view_results_for_GitHub.zip` prepared with this release. They are not yet committed as individual image files in this repository. The archive contains:

- `figures/fig4_x3d_25view_comparison.png`: X-3D qualitative comparison, with the corrected `Spectral-GS` label.
- `figures/fig5_fips_25view_comparison.png`: FIPS qualitative comparison for Pine, Seashell, and Walnut.
- `ablation/fig6_graph_regularization_18scenes.png`: graph-regularization diagnostics over 18 scenes.
- `ablation/fig7_local_roi_comparison.png`: local ROI comparisons and absolute-error maps.

## Important notes

1. Full-volume metrics and 2-D slice metrics have different evaluation scopes and must not be mixed.
2. The FIPS evaluation uses full-view FDK reconstructions as pseudo-reference volumes because physical ground-truth volumes are unavailable. These pseudo-references are not error-free physical ground truth.
3. This release does not include original projection data, reference volumes, full-resolution per-scene 256³ reconstruction arrays, Gaussian checkpoints, or raw per-scene evaluation logs.
4. CSV values are transcribed or extracted from manuscript/figure-source material, not regenerated from raw experiment logs in this release.
5. Comparison methods and datasets retain their own attribution and licensing terms.

The arXiv identifier will be added after the preprint has actually been submitted and assigned an identifier.