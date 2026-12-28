"""Run Endo-2DTAM on C3VD scenes as slam.sh does, and compare the mean metrics with Table I of the paper.

Settings come from the environment: SCENES, VARIANT, RASTER, SEED, DATA_DIR, OUT_DIR, KEEP_MAPS, EXPOSURE_CHECK.

Table I is a mean over ten scenes, so the criterion is only judged when all ten were run (exit code 1 if it
fails). With fewer scenes the numbers are printed without a verdict.
EXPOSURE_CHECK=1 renders the held-out frames of each finished map a second time, with the exposure of the
training frame just before each of them (docker/heldout_exposure.py). This is our addition: it is not the
released evaluation and never enters the criterion.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Order of configs/c3vd/c3vd_base.py (SCENE_NUM is the index)
ALL_SCENES = ["cecum_t1_b", "cecum_t2_b", "cecum_t3_a", "sigmoid_t1_a", "sigmoid_t2_a",
              "sigmoid_t3_a", "trans_t1_b", "trans_t2_c", "trans_t4_a", "trans_t4_b"]
METRICS = ["PSNR", "SSIM", "LPIPS", "RMSE", "ATE"]
PAPER = {  # Table I, mean over the 10 scenes
    "base": [20.21, 0.77, 0.30, 1.87, 0.33],
    "base_ba": [20.21, 0.77, 0.30, 1.87, 0.33],
    "small": [19.52, 0.75, 0.28, 2.24, 0.38],
    "tiny": [19.28, 0.76, 0.24, 2.39, 0.40],
}
TOLERANCE = [1.0, 0.03, 0.03, 0.30, 0.07]  # fixed before the first run; better than the paper is fine


def run(command, env, log):
    with open(log, "a", encoding="utf-8") as f:
        subprocess.run(command, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)


def read_means(path):
    with open(path, encoding="utf-8") as f:
        means = json.load(f)["mean"]
    return [means[m] for m in METRICS]


def show(values, digits):
    return "  ".join(f"{m} {v:.{digits}f}" for m, v in zip(METRICS, values))


def main():
    variant = os.environ.get("VARIANT", "base")
    raster = os.environ.get("RASTER", "e0ed020")
    seed = os.environ.get("SEED", "0")
    data = os.environ.get("DATA_DIR", "/data/C3VD")
    out = os.environ.get("OUT_DIR", "/out")
    scenes = list(dict.fromkeys(os.environ.get("SCENES", " ".join(ALL_SCENES)).split()))
    exposure_check = os.environ.get("EXPOSURE_CHECK", "0") == "1"
    unknown = [s for s in scenes if s not in ALL_SCENES]
    if unknown or not scenes or variant not in PAPER:
        print(f"[demo] unknown scene or variant: {unknown or variant}; scenes: {' '.join(ALL_SCENES)}; "
              f"variants: {' '.join(PAPER)}")
        return 2

    # The scripts use paths relative to the current directory: ./configs, ./data/C3VD, ./experiments
    name = f"{variant}_{raster}_seed{seed}"
    work = os.path.join(out, name)
    os.makedirs(os.path.join(work, "data"), exist_ok=True)
    for source, link in ((os.path.join(REPO, "configs"), "configs"), (data, "data/C3VD")):
        if not os.path.islink(os.path.join(work, link)):
            os.symlink(source, os.path.join(work, link))
    os.chdir(work)

    released = variant in ("base", "tiny") and seed == "0"
    config = "configs/c3vd/c3vd_base.py" if released else os.path.join(REPO, "docker", "c3vd_variants.py")
    env = dict(os.environ, OUTPUT_NAME="run", DOWN_SCALE="4" if variant == "tiny" else "2",
               VARIANT=variant, SEED=seed, PYTHONPATH=os.path.join("/opt/raster", raster))
    print(f"[demo] {name}: config {config}, {len(scenes)} scene(s)", flush=True)

    rows, extra_rows = [], []
    for scene in scenes:
        result = os.path.join("experiments", "run", scene)
        summary, extra = f"{scene}.json", f"{scene}_previous_exposure.json"
        log = f"{scene}.log"
        maps = [os.path.join(result, name) for name in ("params.npz", "means3D.ply")]
        env["SCENE_NUM"] = str(ALL_SCENES.index(scene))
        if os.path.exists(summary):
            print(f"[demo] {scene}: finished in an earlier run, stored result used", flush=True)
        else:
            start = time.time()
            run([sys.executable, os.path.join(REPO, "scripts", "main.py"), config], env, log)
            minutes = (time.time() - start) / 60
            # the metric functions of scripts/calc_metrics.py, but keeping the values per frame
            run([sys.executable, os.path.join(REPO, "docker", "per_frame_metrics.py"),
                 os.path.join("data/C3VD", scene), result, summary], env, log)
            print(f"[demo] {scene}: {minutes:.1f} min", flush=True)
        rows.append(read_means(summary))
        print(f"[demo] {scene:13s} " + show(rows[-1], 3), flush=True)

        if exposure_check:
            if not os.path.exists(extra) and os.path.exists(maps[0]):
                second = os.path.join("experiments", "previous_exposure", scene)
                run([sys.executable, os.path.join(REPO, "docker", "heldout_exposure.py"), scene, result, second],
                    env, log)
                run([sys.executable, os.path.join(REPO, "docker", "per_frame_metrics.py"),
                     os.path.join("data/C3VD", scene), second, extra], env, log)
            if os.path.exists(extra):
                extra_rows.append(read_means(extra))
                print(f"[demo]   extra, exposure of the training frame just before: {show(extra_rows[-1], 3)}",
                      flush=True)
            else:
                print("[demo]   extra not possible: the map of the earlier run was not kept", flush=True)
        if os.environ.get("KEEP_MAPS", "0") == "0":
            for path in maps:
                if os.path.exists(path):
                    os.remove(path)

    mean, std = np.mean(rows, axis=0), np.std(rows, axis=0)
    paper = PAPER[variant]
    if len(extra_rows) == len(scenes):
        print("[demo] extra (not the released evaluation, not part of the criterion), mean: "
              + show(np.mean(extra_rows, axis=0), 2))
    if len(scenes) < len(ALL_SCENES):
        print(f"[demo] mean of {len(scenes)} scene(s): " + show(mean, 2))
        print(f"[demo] RESULT: not judged. The run finished, but Table I is a mean over {len(ALL_SCENES)} scenes and "
              f"this run has {len(scenes)}, so it neither confirms nor contradicts the table.")
        return 0

    print("[demo] mean +- std    " + "  ".join(f"{m} {a:.2f}+-{b:.2f}" for m, a, b in zip(METRICS, mean, std)))
    print("[demo] paper, Table I " + show(paper, 2))
    sign = np.array([-1, -1, 1, 1, 1])  # >0: worse than the paper
    worse = sign * (mean - np.array(paper))
    bad = [m for m, w, t in zip(METRICS, worse, TOLERANCE) if not w <= t]
    for m, value, p, s, t in zip(METRICS, mean, paper, sign, TOLERANCE):
        print(f"[demo]   {m:5s} {value:6.2f}  must be {'>=' if s < 0 else '<='} {p + s * t:5.2f}  "
              + ("outside" if m in bad else "met"))
    print("[demo] RESULT: " + ("PASS" if not bad else "FAIL (outside the tolerance: " + ", ".join(bad) + ")"))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
