"""Variants of configs/c3vd/c3vd_base.py that the paper describes but the released config does not contain.

VARIANT=base_ba: the released Base settings with the bundle adjustment of section III-E switched on
                 (200 iterations every 100 frames; the numbers are already in the released config).
VARIANT=small:   Endo-2DTAM-Small, section IV-A.4: 10 tracking iterations per frame, 10 mapping iterations
                 every 2 frames, p_c = 0.5, a keyframe every 4 frames, 675 x 540 images.
"""
import os
import runpy

base = runpy.run_path(os.path.join("configs", "c3vd", "c3vd_base.py"))
config = base["config"]
group_name, scene_name = base["group_name"], base["scene_name"]  # main.py reads them for its video
variant = os.environ.get("VARIANT", "base")

if variant == "base_ba":
    config["ba"]["do_ba"] = True
elif variant == "small":
    config["tracking"]["num_iters"] = 10
    config["mapping"]["num_iters"] = 10
    config["map_every"] = 2
    config["keyframe_every"] = 4
    config["distance_current_frame_prob"] = 0.5

config["seed"] = int(os.environ.get("SEED", "0"))
