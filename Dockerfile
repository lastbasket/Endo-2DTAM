# Endo-2DTAM (ICRA 2025): surface-normal-aware RGB-D SLAM with 2D Gaussian splatting on C3VD.
#
# Build (compiles the CUDA rasteriser; no GPU needed for the build):
#   docker build -t endo2dtam:demo .            # compiled for the RTX 30 series (8.6);
#                                               # other GPUs: --build-arg CUDA_ARCH="7.5;8.6" (not tested by us)
#
# Data: the preprocessed C3VD archive that the README links (Google Drive, 3 GB):
#   see docker/fetch_data.sh; <data>/C3VD/<scene>/{color,depth,pose.txt}
#
# Run (NVIDIA GPU needed; results go to <out>, which must be writable by the user of the container):
#   docker run --rm --gpus all --user "$(id -u):$(id -g)" \
#     -v <data>/C3VD:/data/C3VD:ro -v <out>:/out endo2dtam:demo
#   Options (-e): SCENES="trans_t1_b cecum_t2_b" (default: all 10), VARIANT=base|base_ba|small|tiny,
#                 RASTER=e0ed020 (HEAD, as in the README) | 7bdbd51 (the commit before the depth change), SEED=0,
#                 EXPOSURE_CHECK=1 (our addition, off by default: see docker/heldout_exposure.py)
#
# Licences: diff-surfel-rasterization and utils/slam_external.py are under the Inria/MPII Gaussian-Splatting
# licence (research and evaluation only, no commercial use).

FROM nvidia/cuda:11.8.0-devel-ubuntu22.04 AS builder
ARG CUDA_ARCH="8.6"
ENV DEBIAN_FRONTEND=noninteractive MAX_JOBS=2 TORCH_CUDA_ARCH_LIST=${CUDA_ARCH}
RUN apt-get update && apt-get install -y --no-install-recommends git python3-dev python3-pip python3-venv ninja-build \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir "pip<25" "setuptools==65.5.1" wheel
# As in the README. There is no "cu118" wheel of torch 1.13.1, so pip takes the one of PyPI (CUDA 11.7).
RUN /opt/venv/bin/pip install --no-cache-dir torch==1.13.1 torchvision==0.14.1
# requirements.txt without what the SLAM and its evaluation do not import (open3d, plotly, trimesh, jupyter,
# cyclonedds), with opencv 4.9.0 -> 4.9.0.80 (4.9.0 does not exist) and versions that fit torch 1.13.1.
RUN /opt/venv/bin/pip install --no-cache-dir numpy==1.21.5 Pillow==9.2.0 matplotlib==3.5.2 tqdm==4.65.0 \
    opencv-python==4.9.0.80 imageio==2.34.0 tifffile==2023.2.28 scipy==1.10.1 kornia==0.6.12 \
    natsort==8.4.0 pyyaml==6.0.1 lpips==0.1.4 torchmetrics==1.2.1 pytorch-msssim==1.0.0 "setuptools==65.5.1"
# Two versions of the 2DGS rasteriser, chosen at run time with PYTHONPATH (see docker/run_demo.py).
# simple-knn, also in the README, is not imported by any file of this repository.
RUN git clone --recursive https://github.com/hbb1/diff-surfel-rasterization.git /src/dsr \
    && cd /src/dsr \
    && for c in e0ed020 7bdbd51; do \
         git checkout -q "$c" && git submodule update --init --recursive && rm -rf build ./*.egg-info \
         && /opt/venv/bin/pip install --no-cache-dir --no-build-isolation --no-deps --target "/opt/raster/$c" . \
         || exit 1; \
       done

FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates python3 libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/raster /opt/raster
ENV PATH=/opt/venv/bin:$PATH TORCH_HOME=/opt/torch MPLBACKEND=Agg PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
# AlexNet weights that LPIPS (metric) loads
RUN python3 -c "import torchvision; torchvision.models.alexnet(weights='IMAGENET1K_V1')" && chmod -R a+rX /opt/torch
WORKDIR /opt/endo2dtam
COPY . .
RUN mkdir -p /out && chmod 1777 /out && useradd --create-home demo
ENV HOME=/tmp
USER demo
CMD ["python3", "docker/run_demo.py"]
