# syntax=docker/dockerfile:1
# gufo inference engine for AMD Strix Halo (gfx1151).
#
# Model weights are NOT baked into the image. Download them on the host with
# scripts/docker-build.sh and mount the directory read-only at runtime:
#   docker run --device /dev/kfd --device /dev/dri \
#     -v "$HOME/models:/models:ro" -p 8900:8900 gufo:latest
#
# Two runtime targets:
#   runtime-gpu  GPU only; the default for a plain `docker build` (last stage).
#   runtime-npu  XDNA2 NPU prefill support. Build it with
#                --build-context xrt=<XRT prefix> --target runtime-npu
#                (scripts/docker-build.sh does this when NPU is enabled).
#                The host XRT installation is mounted read-only at runtime.

FROM rocm/dev-ubuntu-24.04 AS deps

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
      cmake \
      ninja-build \
      pkg-config \
      uuid-dev \
      libicu-dev \
      libcurl4-openssl-dev \
      libssl-dev \
      libpng-dev \
      libjpeg-dev \
      libwebp-dev \
    && rm -rf /var/lib/apt/lists/*

FROM deps AS base

WORKDIR /src
COPY CMakeLists.txt CMakePresets.json version.txt ./
COPY cmake/ cmake/
COPY src/ src/
COPY tools/ tools/
COPY tests/ tests/

FROM base AS builder-gpu
RUN --mount=type=cache,target=/root/.cache \
    cmake -S . -B build/release -G Ninja \
      -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DBUILD_TESTING=OFF \
      -DENGINE_ENABLE_HIP=ON && \
    cmake --build build/release --parallel "$(nproc)"

FROM base AS builder-npu
# The xrt build context is an XRT prefix (include/xrt/xrt_bo.h + lib/);
# scripts/docker-build.sh auto-detects it (/opt/xilinx/xrt or /usr/local).
COPY --from=xrt include/ /opt/xrt/include/
COPY --from=xrt lib/ /opt/xrt/lib/
RUN --mount=type=cache,target=/root/.cache \
    cmake -S . -B build/release -G Ninja \
      -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DBUILD_TESTING=OFF \
      -DENGINE_ENABLE_HIP=ON \
      -DGUFO_ENABLE_NPU=ON \
      -DGUFO_XRT_INCLUDE_DIR=/opt/xrt/include \
      -DGUFO_XRT_LIB_DIR=/opt/xrt/lib && \
    cmake --build build/release --parallel "$(nproc)"

FROM deps AS runtime-base

COPY scripts/docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
COPY LICENSE NOTICE /usr/share/doc/gufo/

RUN chmod 0755 /usr/local/bin/docker-entrypoint.sh && mkdir -p /var/cache/gufo /models

ENV LD_LIBRARY_PATH=/opt/rocm/lib

EXPOSE 8900

# Liveness: the OpenAI-compatible API answers on 8900 once the model loads.
HEALTHCHECK --interval=30s --timeout=5s --start-period=600s --retries=3 \
  CMD ["curl", "-fsS", "-o", "/dev/null", "http://127.0.0.1:8900/v1/models"]

ENTRYPOINT ["docker-entrypoint.sh"]

FROM runtime-base AS runtime-npu

COPY --from=builder-npu /src/build/release/gufo /usr/local/bin/gufo
COPY --from=builder-npu /src/tools/npu /opt/gufo/tools/npu

LABEL com.gufo.npu="on"

FROM runtime-base AS runtime-gpu

COPY --from=builder-gpu /src/build/release/gufo /usr/local/bin/gufo

LABEL com.gufo.npu="off"
