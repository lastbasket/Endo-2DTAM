"""Metrics of one scene with the authors' functions (scripts/calc_metrics.py), kept per frame.

Usage: per_frame_metrics.py <gt scene folder> <result scene folder> <output json>
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from calc_metrics import metric_single  # noqa: E402

gt_dir, result_dir, out_json = sys.argv[1:4]
m = metric_single(gt_dir, result_dir)
psnr, ssim, lpips, rmse = ([float(v) for v in values] for values in m["lists"])
position_error = np.linalg.norm(np.asarray(m["traj"][0]) - np.asarray(m["traj"][1]), axis=0)
result = {
    "mean": {
        "PSNR": float(m["rgb"][0]), "SSIM": float(m["rgb"][1]), "LPIPS": float(m["rgb"][2]),
        "RMSE": float(m["depth"][0]), "ATE": float(m["pose"][0]),
    },
    "per_frame": {
        "PSNR": psnr, "SSIM": ssim, "LPIPS": lpips, "RMSE": rmse,
        "ATE": [float(v) for v in position_error],
    },
}
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(result, f)
