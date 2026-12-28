---
venue: ICRA
year: 2025
repo: lastbasket__Endo-2DTAM
url: https://github.com/lastbasket/Endo-2DTAM
commit: aa5f226
paper: Advancing Dense Endoscopic Reconstruction with Gaussian Splatting-Driven Surface Normal-Aware Tracking and Mapping
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.py, docker/heldout_exposure.py, docker/per_frame_metrics.py, docker/c3vd_variants.py, docker/fetch_data.sh
base_image: ubuntu:22.04 (built in nvidia/cuda:11.8.0-devel-ubuntu22.04)
gpu_required: "yes"
data: "downloaded: preprocessed C3VD linked in the README (Google Drive, 3.0 GB); EndoGSLAM's reference renders (1.5 GB) only to check the evaluator"
demo: "slam.sh without changes to the method: SLAM and held-out evaluation on the 10 C3VD scenes, means compared with Table I"
run_command: "docker build -t endo2dtam:demo . && docker run --rm --gpus all --user \"$(id -u):$(id -g)\" -v <data>/C3VD:/data/C3VD:ro -v <out>:/out endo2dtam:demo"
result: partial
result_detail: "FAIL on our criterion (4 of 5 metrics): released Base, 10 C3VD scenes, authors' evaluator: PSNR 17.98 dB (paper 20.21), MS-SSIM 0.76 (0.77), LPIPS 0.26 (0.30), depth RMSE 1.86 mm (1.87), trajectory error 0.39 mm (0.33); the released evaluation gives held-out frames the exposure of an unrelated frame, with the neighbouring frame's the same maps reach 20.03 dB, 20.09 dB with the paper's bundle adjustment (checked afterwards)"
fixes: "torch 1.13.1 with CUDA 11.7 from PyPI (there is no cu118 build of it); opencv-python 4.9.0 does not exist, 4.9.0.80 used; unused requirements left out; rasteriser pinned; maths threads limited to the CPU limit; config files for the paper's bundle adjustment and Small variant, which are not released"
image_size: 4.5 GB
build_minutes: 11
work_minutes: 500 (mostly unattended runs)
date: "2026-12-28"
---

## Summary

Endo-2DTAM is an RGB-D SLAM for endoscopy that optimises a map of flat Gaussians (surfels) online, separately for every scene; no network is trained. We ran the authors' own script and settings on all ten C3VD scenes of the paper and computed the metrics with the authors' evaluation code.

**Four of the five numbers of Table I (Base) come out: depth error 1.86 mm (paper 1.87), MS-SSIM 0.76 (0.77), LPIPS 0.26 (0.30), trajectory error 0.39 mm (0.33). The PSNR does not: 17.98 dB against 20.21.** Our criterion, written before the first run, asked for all five, so the result is `partial`.

We found a cause for most of the PSNR gap. When it renders a held-out image, the released evaluation applies the exposure correction of an unrelated frame. With the correction of the frame just before the held-out one, the same maps give 20.03 dB; maps made with the bundle adjustment that the paper describes give 20.09 dB. That check was made afterwards and does not change the verdict.

## Repository

One commit on GitHub (3 March 2025), one branch, no licence file. `utils/slam_external.py` and the rasteriser `diff-surfel-rasterization` are under the Inria/MPII Gaussian-Splatting licence (research and evaluation only, no commercial use); therefore **the image is not offered for download**. Eight open issues; issue 8 reports, without an answer, much worse numbers for the Base method than ours (PSNR 15.4, depth 6.1 mm, trajectory 2.1 mm). We did not see such values with the Base settings and do not know the cause.

`slam.sh` runs `scripts/main.py` and `scripts/calc_metrics.py` for the ten scenes. The released config covers Base (`DOWN_SCALE=2`) and Tiny (`DOWN_SCALE=4`). It does not contain the Small variant, and the bundle adjustment of section III-E is switched off (`do_ba=False`, `configs/c3vd/c3vd_base.py:38`).

## Steps

1. Read the paper (arXiv 2501.19319), Table I also from the page image, and all issues. There is only one branch.
2. Pass criterion, written before the first run and not changed. The authors' script, seed 0, all ten scenes; each mean may be worse than Table I (Base) by at most 1.0 dB PSNR, 0.03 MS-SSIM, 0.03 LPIPS, 0.30 mm depth RMSE and 0.07 mm trajectory error. Secondary sets with the same tolerances, not deciding: Base with bundle adjustment, Tiny, Small, and an older version of the rasteriser.
3. Checked the evaluator first. The README's data folder also holds the renders of EndoGSLAM, a baseline of Table I. The evaluation code gives 22.03 dB / 0.769 / 0.221 / 1.85 mm / 0.338 mm for them; Table I says 22.16 / 0.77 / 0.22 / 2.17 / 0.34. The evaluator is therefore right, except perhaps for the depth of that baseline.
4. Built the image. The install steps of the README need changes. Its torch line works, but torch 1.13.1 has no "cu118" build, so pip takes the CUDA 11.7 one from PyPI. The requirements stop, because `opencv-python==4.9.0` does not exist (4.9.0.80 does). `simple-knn`, open3d, plotly, trimesh, jupyter and cyclonedds are not imported by the SLAM or its evaluation and were left out.
5. Mistakes of ours, none of which touched the method: a headless OpenCV build that stopped `main.py` in its last line (`cv2.destroyAllWindows`), after all results were written; a wrapper that read its result file twice; two names missing in our config for the bundle adjustment, again after the results were written (its first two scenes were evaluated from those files). Set A was started again from its first scene after the first of these, and once more to limit the maths threads (step 6).
6. The maths library started 16 threads against a limit of 2 CPUs, which made a frame three to four times slower. With 2 threads the time is limited by the shared GPU.
7. Ran the sets, about seven hours in total. The older rasteriser was limited to five scenes, decided before its first run, to keep to the time.

## Result

Means over the ten scenes, standard deviation in brackets. Bold: outside the tolerance.

| Set | PSNR (dB) | MS-SSIM | LPIPS | Depth RMSE (mm) | Trajectory error (mm) |
| --- | --- | --- | --- | --- | --- |
| Paper, Base (Table I) | 20.21 (1.76) | 0.77 (0.07) | 0.30 (0.05) | 1.87 (0.63) | 0.33 (0.22) |
| **A: released Base (decides)** | **17.98** (1.75) | 0.76 (0.09) | 0.26 (0.06) | 1.86 (0.65) | 0.39 (0.23) |
| B: Base with bundle adjustment | **17.90** (1.78) | 0.76 (0.08) | 0.31 (0.06) | 1.93 (0.66) | 0.38 (0.21) |
| Paper, Tiny | 19.28 (2.48) | 0.76 (0.09) | 0.24 (0.09) | 2.39 (0.62) | 0.40 (0.26) |
| C: released Tiny | 18.76 (2.17) | 0.74 (0.10) | **0.28** (0.06) | 2.38 (0.88) | **0.53** (0.32) |
| Paper, Small | 19.52 (2.18) | 0.75 (0.09) | 0.28 (0.08) | 2.24 (0.61) | 0.38 (0.25) |
| D: Small, our config from the text | **18.21** (2.01) | 0.73 (0.09) | 0.28 (0.05) | **3.05** (1.60) | **0.88** (1.23) |

Set A per scene:

| Scene | PSNR | MS-SSIM | LPIPS | Depth RMSE | Trajectory | PSNR with the neighbour's exposure |
| --- | --- | --- | --- | --- | --- | --- |
| cecum_t1_b | 19.27 | 0.777 | 0.253 | 1.34 | 0.96 | 21.74 |
| cecum_t2_b | 13.87 | 0.576 | 0.381 | 2.29 | 0.62 | 18.93 |
| cecum_t3_a | 17.15 | 0.796 | 0.215 | 1.04 | 0.21 | 19.59 |
| sigmoid_t1_a | 19.85 | 0.882 | 0.171 | 0.92 | 0.33 | 22.30 |
| sigmoid_t2_a | 19.27 | 0.666 | 0.264 | 1.83 | 0.25 | 19.36 |
| sigmoid_t3_a | 16.55 | 0.768 | 0.321 | 2.06 | 0.48 | 19.02 |
| trans_t1_b | 19.29 | 0.861 | 0.206 | 1.47 | 0.22 | 21.88 |
| trans_t2_c | 19.34 | 0.849 | 0.241 | 2.34 | 0.22 | 19.54 |
| trans_t4_a | 17.10 | 0.701 | 0.289 | 2.17 | 0.35 | 18.17 |
| trans_t4_b | 18.09 | 0.719 | 0.263 | 3.18 | 0.24 | 19.72 |

**The exposure of the held-out frames.** The method estimates a brightness correction for every training frame and keeps them in a list. `utils/eval_helpers.py:316` renders held-out frame number *k* (image 8k+7) with entry *k* of that list, which is training frame *k*, usually far away in the video. We found no convention under which that is right: the list has one entry per training frame, and held-out frames get none. We rendered the saved maps again. Entry *k* gives the released PSNR to three decimals; the entry of image 8k+6 gives:

| Set | Entry *k* (released) | Image just before | No correction | Paper |
| --- | --- | --- | --- | --- |
| A: Base | 17.98 | 20.03 | 16.65 | 20.21 |
| B: Base with bundle adjustment | 17.90 | 20.09 | 16.56 | 20.21 |
| C: Tiny | 18.76 | 19.16 | 16.95 | 19.28 |
| D: Small | 18.21 | 18.63 | 16.19 | 19.52 |

MS-SSIM and LPIPS change by at most 0.01 (means). With the neighbour's exposure, set B is within 0.12 dB, 0.004, 0.001, 0.07 mm and 0.05 mm of the paper's Base row. Were the paper's numbers made with a different version of this line? Not confirmed.

**Bundle adjustment (Table V, trans_t1_b).** Without it the paper gives 19.24 dB, 1.46 mm and 0.25 mm; we get 19.29 dB, 1.47 mm (as RMSE; the column says "L1", our L1 is 0.43 mm) and 0.22 mm. With it the paper gives 22.87 dB, 1.43 mm and 0.22 mm; we get 18.37 dB, 1.30 mm and 0.20 mm. The depth and trajectory agree, the gain of 3.6 dB does not appear. With the neighbour's exposure we get 21.88 dB without and 21.16 dB with bundle adjustment. Over the ten scenes it changes the PSNR by less than 0.1 dB in either way of counting.

**Small and Tiny.** In set D the tracking was lost in sigmoid_t1_a (trajectory error 4.51 mm, depth 7.14 mm); without that scene the means are 18.31 dB, 2.59 mm and 0.47 mm. A repetition of that scene with seed 1 gave 1.52 mm and 3.30 mm: also poor, and very different from the first. In set C, trans_t4_a has a trajectory error of 1.33 mm; the other nine average 0.44 mm.

**Older rasteriser.** The README installs the newest `diff-surfel-rasterization` (e0ed020, November 2024), which computes depth differently from the version available when the paper was submitted. With the last commit before that change (7bdbd51) the five scenes we ran give on average 18.53 dB / 0.759 / 0.245 / 2.11 mm / 0.23 mm; set A gives 18.62 / 0.759 / 0.253 / 2.20 / 0.26 on the same five. The choice does not explain the PSNR.

**Repetition.** The code is not deterministic with a fixed seed. trans_t2_c, set A, seed 0 twice: 19.34 and 19.12 dB, 2.34 and 2.56 mm, 0.22 and 0.20 mm. trans_t1_b with seeds 0 and 1: 19.29 and 19.08 dB, 1.47 and 1.51 mm, 0.22 and 0.22 mm. The full sets were run once.

**Time per frame** (tracking / mapping), only indicative because the GPU was shared: 0.55 / 0.62 s for set A and 0.11 / 0.15 s for set C on an RTX 3090; the paper gives 0.175 / 0.171 s and 0.046 / 0.066 s on an RTX 4090 (Table II).

Output of the final image for set A, from the stored per-scene results:

```
[demo] base_e0ed020_seed0: config configs/c3vd/c3vd_base.py, 10 scene(s)
[demo] cecum_t1_b    PSNR 19.267  SSIM 0.777  LPIPS 0.253  RMSE 1.344  ATE 0.956
[demo] cecum_t2_b    PSNR 13.873  SSIM 0.576  LPIPS 0.381  RMSE 2.294  ATE 0.617
[demo] cecum_t3_a    PSNR 17.151  SSIM 0.796  LPIPS 0.215  RMSE 1.037  ATE 0.213
[demo] sigmoid_t1_a  PSNR 19.846  SSIM 0.882  LPIPS 0.171  RMSE 0.923  ATE 0.326
[demo] sigmoid_t2_a  PSNR 19.269  SSIM 0.666  LPIPS 0.264  RMSE 1.828  ATE 0.249
[demo] sigmoid_t3_a  PSNR 16.553  SSIM 0.768  LPIPS 0.321  RMSE 2.063  ATE 0.481
[demo] trans_t1_b    PSNR 19.286  SSIM 0.861  LPIPS 0.206  RMSE 1.467  ATE 0.218
[demo] trans_t2_c    PSNR 19.339  SSIM 0.849  LPIPS 0.241  RMSE 2.339  ATE 0.224
[demo] trans_t4_a    PSNR 17.103  SSIM 0.701  LPIPS 0.289  RMSE 2.172  ATE 0.346
[demo] trans_t4_b    PSNR 18.088  SSIM 0.719  LPIPS 0.263  RMSE 3.179  ATE 0.241
[demo] mean +- std    PSNR 17.98+-1.75  SSIM 0.76+-0.09  LPIPS 0.26+-0.06  RMSE 1.86+-0.65  ATE 0.39+-0.23
[demo] paper, Table I PSNR 20.21  SSIM 0.77  LPIPS 0.30  RMSE 1.87  ATE 0.33
[demo] RESULT: FAIL (outside the tolerance: PSNR)
```

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/lastbasket__Endo-2DTAM.git
cd lastbasket__Endo-2DTAM
docker build -t endo2dtam:demo .                  # other GPUs than the RTX 30 series: --build-arg CUDA_ARCH="8.9"
pip install gdown && docker/fetch_data.sh <data>  # 3 GB, unpacked 4.9 GB
mkdir -p <out>
docker run --rm --gpus all --user "$(id -u):$(id -g)" -v <data>/C3VD:/data/C3VD:ro -v <out>:/out endo2dtam:demo
```

One scene, about 5 minutes: add `-e SCENES=trans_t2_c`. Other sets: `-e VARIANT=base_ba|tiny|small`, `-e RASTER=7bdbd51`. Metrics per frame are written to `<out>/<set>/<scene>.json`. The exit code is 1 and the last line says FAIL when the means are outside the tolerance, as in our set A. In the version of this pull request, runs with fewer than ten scenes print their numbers without a verdict.

## Limitations / notes

- An NVIDIA GPU is required; the rasteriser has no CPU version. The process was seen using up to 5.4 GB of GPU memory; that is a sample, not a measured maximum.
- Containers ran with 2 CPUs and 24 GB, builds with 2 jobs.
- The baselines, the ablations of Tables III and IV, and the rendering speed were not run.
- Small is our reading of section IV-A.4: 10 tracking iterations per frame, 10 mapping iterations every 2 frames, p_c = 0.5, a keyframe every 4 frames, 675 x 540 images. The text says "1/2 resolution" and "1/4" for Tiny, which fits `DOWN_SCALE` 2 and 4 in the config, so Small has the image size of Base.
- What the metrics mean in the code: "SSIM" is MS-SSIM; the trajectory error is the mean error after alignment, not the RMSE, and it is taken on the translation vectors of the world-to-camera matrices, not on the camera centres (small effect, see the reviewer note); both are applied equally to EndoGSLAM's renders. The depth in the preprocessed data has 8 bits, steps of 0.39 mm.
- The paper gives EndoGSLAM-H a depth error of 2.17 mm. The renders its authors published give 1.85 mm with this evaluator, the same as set A. The complete row (22.16 ± 2.66, 0.77 ± 0.08, 0.22 ± 0.05, 2.17 ± 1.26, 0.34 ± 0.21) is the one of EndoGSLAM's own paper (arXiv 2403.15124), so the difference lies between that paper and the renders published with it, not in Endo-2DTAM.
- The renders and per-frame metrics are kept by us and are not in this repository. The exposure check can be repeated with `-e EXPOSURE_CHECK=1` in this branch (`docker/heldout_exposure.py`).

## Reviewer note (2026-12-28)

Recomputed with a separate script from the saved renders, depth maps, poses and exposure lists of sets A and B:

- PSNR, depth RMSE and trajectory error agree with the table for all 20 scenes (means 17.98 dB, 1.86 mm, 0.39 mm and 17.90 dB, 1.93 mm, 0.38 mm).
- **Exposure:** without rendering again, the exposure of entry *k* was removed from each saved held-out image and that of the training frame just before it applied. The mean
  PSNR goes from 17.98 to 19.98 dB (A) and from 17.90 to 20.03 dB (B); the training frame just after gives the same. This is slightly below the 20.03 and 20.09 dB of the
  new renders, as expected, because the saved images are already clipped to 0..1. All 20 scenes improve, by 0.1 to 5.7 dB. Lines 296-316 of `utils/eval_helpers.py` and line 412
  of `scripts/main.py` confirm that the list has one entry per training frame and that the held-out frames read it with their own counter.
- **Trajectory error:** `metrics_helper.py` aligns `[:3, 3]` of the world-to-camera matrices. On the camera centres the means are 0.40 mm (A) and 0.42 mm (B) instead of 0.39 and
  0.38. SplaTAM-type code does this often; the tables of the paper presumably use the same count.
- The criterion file is older than the first run. The decision stays with the released evaluation: PSNR is outside the limit, so `partial`.

## Test of this branch

2026-12-28, image built from a fresh clone of the branch (all layers up to the copy of the repository came from the build cache), containers with `--cpus=2 --memory=24g`, shared RTX 3090. The ten-scene sets were not repeated.

- **Demo on two short scenes** with `EXPOSURE_CHECK=1`: trans_t2_c 19.16 dB, 0.844, 0.235, 2.53 mm, 0.18 mm, and 19.37 dB with the exposure of the training frame just before; trans_t4_a 17.05 dB, 0.704, 0.285, 2.11 mm, 0.37 mm, and 18.17 dB. The demo gives no verdict, exit code 0. The two scenes took 8 minutes together. The differences to set A are the variation described under "Repetition".
- **Ten-scene verdict**, computed by the new version of the demo from the stored results of set A: the same means, PSNR outside the limit and the other four met, `FAIL`, exit code 1.
- **Exposure index.** For every held-out frame of the ten scenes, `total_time_idx - total_time_idx // 8 - 1` is the training index of the image just before. First held-out frame: image 7, index 6, image 6. Last one in trans_t2_c: image 231, index 202 of 205, image 230; the released line takes index 28 there, image 32.
- **Exposure check with the authors' own `eval_save`** on two maps of set A (trans_t2_c and cecum_t2_b). With the list unchanged, the images are identical, byte for byte, to those of the run, and so are the metrics. With the exposure of the training frame just before, the PSNR goes from 19.339 to 19.538 dB and from 13.873 to 18.928 dB, as in the table above. A copy of `utils/eval_helpers.py` with only that index changed gives the same images, byte for byte. Depth and trajectory error do not change.
- **One fact against the simplest explanation:** without bundle adjustment, Table V gives 19.24 dB for trans_t1_b. We get 19.29 dB with the released line and 21.88 dB with the other index. So this number of the paper agrees with the released line, while the Base row of Table I agrees with the other index.
- **Install lines of the README**, tried with pip 23.0.1 and Python 3.10. The torch line resolves, to the CUDA 11.7 build of PyPI (the cu118 index starts at 2.0.0). `opencv-python==4.9.0`: no matching distribution. `pip install diff-surfel-rasterization` after the clone: no matching distribution, because without `./` pip searches PyPI; the folder `third_party/glm` is also empty without `--recursive`. `pip install simple-knn` finds a package on PyPI (2.0.1) instead of the clone.
- **Data:** `docker/fetch_data.sh` starts the download without an account or a form (stopped after 0.27 GB; the complete download was made during the replication). C3VD is under CC BY-NC-SA 4.0.
- **Changes to the files after the replication:** `docker/heldout_exposure.py` and `.dockerignore` are new. `docker/run_demo.py` prints each criterion with its limit, says when a stored result is used, and gives no verdict for fewer than ten scenes. The limits are the same. In the Dockerfile only comments changed.
