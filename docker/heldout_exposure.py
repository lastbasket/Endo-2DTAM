"""Render the held-out frames of a finished run again, with the exposure of the training frame just before each.

This is NOT the released evaluation. utils/eval_helpers.py renders held-out frame k (image 8k+7) with entry k of
the exposure list, which has one entry per training frame. Here the authors' own eval_save() is called with a
list whose entry k is the exposure of image 8k+6, the training frame just before (training index 7k+6).
Nothing else changes, and no file of the authors is modified.

Usage (from the folder of the run): heldout_exposure.py <scene> <result folder> <output folder> [released]
With "released" the list stays as it is, as a control: this must give the numbers of the run itself.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datasets.gradslam_datasets import load_dataset_config  # noqa: E402
from utils.eval_helpers import eval_save  # noqa: E402
from utils.slam_helpers import get_dataset  # noqa: E402

TENSORS = ("means3D", "rgb_colors", "unnorm_rotations", "logit_opacities", "log_scales", "feature_rest",
           "cam_unnorm_rots", "cam_trans")


def main():
    scene, result, output = sys.argv[1:4]
    released = sys.argv[4:] == ["released"]
    saved = np.load(os.path.join(result, "params.npz"), allow_pickle=True)
    params = {k: torch.tensor(saved[k]).cuda().float() for k in TENSORS if k in saved.files}
    exposures = torch.load(os.path.join(result, "eval", "exp.ckpt"))
    data_config = load_dataset_config("configs/data/c3vd.yaml")
    data_config["use_dep"] = True
    train, heldout = (get_dataset(
        config_dict=data_config, basedir="data/C3VD", sequence=scene, start=0, end=-1, stride=1,
        desired_height=int(saved["org_height"]), desired_width=int(saved["org_width"]), device="cuda:0",
        relative_pose=True, ignore_bad=False, use_train_split=True, train_or_test=part)
        for part in ("train", "test"))
    if len(exposures) != len(train):
        raise SystemExit(f"{len(exposures)} exposures for {len(train)} training frames")

    chosen = list(exposures)
    for k in range(len(heldout)):
        total = 8 * k + 7                      # image number, as total_time_idx in eval_save
        previous = total - total // 8 - 1      # training index of the image before it
        number = [int(os.path.basename(p).split(".")[0].split("_")[0])
                  for p in (train.color_paths[previous], heldout.color_paths[k])]
        if number[1] - number[0] != 1:
            raise SystemExit(f"held-out frame {k}: images {number} are not neighbours")
        if not released:
            chosen[k] = exposures[previous]
    print(f"{scene}: {len(train)} training and {len(heldout)} held-out frames, neighbours checked")
    with torch.no_grad():
        eval_save([train, heldout, "C3VD"], params, output, sil_thres=0.5, mapping_iters=1, add_new_gaussians=True,
                  exp_list=chosen)
    os.remove(os.path.join(output, "exp.ckpt"))  # the reordered list: of no use for anything else


if __name__ == "__main__":
    main()
