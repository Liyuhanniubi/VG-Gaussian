# Licensing and attribution

This repository is a partial code release and contains code with different provenance.

## R²-Gaussian / Inria-derived code

Files under `fact_gs/r2_gaussian/` include code derived from the R²-Gaussian and Inria Gaussian-Splatting projects. The applicable license is retained at:

- [`fact_gs/r2_gaussian/LICENSE.md`](fact_gs/r2_gaussian/LICENSE.md)

That license includes research/evaluation and non-commercial-use restrictions. Read it before using, modifying, or redistributing those files. Preserve the original copyright and attribution notices. This repository does not replace or broaden those terms.

## Other files in this partial release

No blanket open-source license is granted for files outside `fact_gs/r2_gaussian/` by this partial snapshot. Unless a file contains its own license notice or a separate written permission is provided, all rights remain with the respective copyright holders. Do not assume that the entire repository is MIT-licensed.

## External dependencies

CUDA extensions and external packages (including TIGRE, `simple_knn`, the CT rasterizer, voxelizer, fused TV, and fused SSIM) are not vendored here. Each dependency is governed by its own license and distribution terms.
