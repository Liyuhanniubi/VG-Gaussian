# coding: utf-8
"""Convert user-supplied NumPy projections and metadata to the baseline pickle format."""
import json
import pickle
import sys
from pathlib import Path
import numpy as np


def main(src: str):
    d = Path(src)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    proj = np.load(d / "proj_train.npy")
    ang = np.load(d / "angles.npy")
    gt = np.load(d / "vol_gt.npy")
    n = int(proj.shape[0])
    out = dict(meta)
    out.update(numTrain=n, numVal=n, dVoxel=(np.asarray(meta["sVoxel"], dtype=float) /
        np.asarray(meta["nVoxel"], dtype=float)).tolist())
    out["train"] = dict(projections=proj, angles=ang)
    out["val"] = dict(projections=proj, angles=ang)
    out["image"] = gt
    dst = d / f"{d.name}.pickle"
    with open(dst, "wb") as f:
        pickle.dump(out, f)
    print("wrote", dst, proj.shape, gt.shape)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python tools/npy_to_pickle.py /path/to/your_scene")
    main(sys.argv[1])
