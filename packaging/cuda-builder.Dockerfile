# Build environment for the CUDA release tarball; see release-cuda.sh.
#
# Ubuntu 24.04 (glibc 2.39) on purpose: it is the oldest glibc the prebuilt
# ONNX Runtime links against, so it is the baseline the CPU tarball from CI
# has too. Rust is not in the image: release-cuda.sh keeps it in its cache
# directory, next to the cargo downloads.

ARG CUDA_IMAGE=nvidia/cuda:13.3.1-devel-ubuntu24.04
FROM ${CUDA_IMAGE}

RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      build-essential cmake pkg-config git curl ca-certificates \
      libxkbcommon-dev libwayland-dev \
 && rm -rf /var/lib/apt/lists/*
