#!/usr/bin/env bash
# Run the gufo server image with the host model directory mounted read-only.
#
# Usage: scripts/docker-run.sh [KIND] [extra gufo serve args...]
#   KIND: flash-next (default), 27b, 35b, qwen4-35b, ling32
#
# NPU: when the image is the NPU variant you are asked whether to use the
# XDNA2 NPU. Enabled: the GPU fabric clock is pinned for the lifetime of the
# container and released when it stops. A clock that is already held (e.g. by
# hand) is left untouched; only a hold this script took is released on exit.
# Pinning uses sudo -n, so it never blocks on a password prompt — pin it
# beforehand with: sudo tools/npu/fabric-clock.sh hold. Explicitly disabled:
# any leftover hold is released. GUFO_NPU=1/0 skips the question.
#
# GUFO_MODEL_DIR is mounted read-only at /models. Absolute symlinks inside
# it that point outside the mount (e.g. a drafter directory linked in from
# another tree) are bound at their original paths automatically, so they
# resolve inside the container too.
#
# Env: GUFO_MODEL_DIR (default $HOME/models), IMAGE (default gufo:latest),
#      PORT (host port, default 8900), GUFO_KIND, GUFO_NPU,
#      XRT_DIR (auto-detected: /opt/xilinx/xrt, then /usr/local).
#      GUFO_MODEL, GUFO_MTP, GUFO_DFLASH, GUFO_CONTEXT, GUFO_EFFORT,
#      GUFO_SERVED_NAME, GUFO_CACHE_DIR, GUFO_CACHE_BYTES are passed through
#      to the container when set.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(dirname "$SCRIPT_DIR")
FABRIC="$REPO_ROOT/tools/npu/fabric-clock.sh"

MODEL_DIR=${GUFO_MODEL_DIR:-$HOME/models}
IMAGE=${IMAGE:-gufo:latest}
PORT=${PORT:-8900}
KIND=${GUFO_KIND:-flash-next}
XRT_DIR=${XRT_DIR:-/opt/xilinx/xrt}

if [ $# -ge 1 ] && [ "${1#-}" = "$1" ]; then KIND=$1; shift; fi

[ -d "$MODEL_DIR" ] || {
  echo "model directory not found: $MODEL_DIR" >&2
  echo "run scripts/docker-build.sh first, or set GUFO_MODEL_DIR" >&2
  exit 1
}

command -v docker >/dev/null 2>&1 || { echo "docker not found in PATH" >&2; exit 1; }

NPU_BUILT=$(docker image inspect -f '{{index .Config.Labels "com.gufo.npu"}}' "$IMAGE" 2>/dev/null || echo off)

NPU=${GUFO_NPU:-}
NPU_EXPLICIT=0
if [ -n "$NPU" ]; then
  NPU_EXPLICIT=1
elif [ "$NPU_BUILT" = on ] && [ -t 0 ] && [ -t 1 ]; then
  read -rp '> enable XDNA2 NPU prefill? [y/N]: ' ans
  case "$ans" in y | Y | yes) NPU=1 ;; *) NPU=0 ;; esac
  NPU_EXPLICIT=1
fi
NPU=${NPU:-0}

# status only reads sysfs, so it never needs sudo.
fabric_held() { "$FABRIC" status 2>/dev/null | grep -q '^held'; }

find_xrt_lib() {
  local cand
  for cand in ${XRT_DIR:+$XRT_DIR} /opt/xilinx/xrt /usr/local; do
    [ -f "$cand/lib/libxrt_core.so.2" ] && { printf '%s' "$cand"; return 0; }
  done
  return 1
}

# Releases only a hold THIS script took (FABRIC_HELD=1); a manually held
# clock is left alone. sudo -n so we never block on a password prompt.
release_fabric() {
  if [ "${FABRIC_HELD:-0}" = 1 ]; then
    if sudo -n "$FABRIC" release >/dev/null 2>&1; then
      echo "fabric clock released"
    else
      echo "WARNING: could not release the fabric clock (no passwordless sudo);" >&2
      echo "         run: sudo tools/npu/fabric-clock.sh release" >&2
    fi
  fi
  FABRIC_HELD=0
}

DEVICES=(--device /dev/kfd --device /dev/dri)
# XRT/AIE buffer objects pin memory against RLIMIT_MEMLOCK; the 8 MB docker
# default makes NPU setup fail with mmap EAGAIN.
ULIMITS=(--ulimit memlock=-1:-1)
MOUNTS=(-v "$MODEL_DIR:/models:ro")
# Loom prefill sidecar (qwen4-35b): mount the directory prepared with
# tools/loom/README.md. Its prompt image lives in /dev/shm, which docker caps at
# 64 MB, so the container gets a larger tmpfs.
LOOM_HOST_DIR=${GUFO_LOOM_DIR:-$HOME/.local/share/gufo/loom/qwen4}
SHM=()
if [ "$KIND" = qwen4-35b ] && [ "${GUFO_LOOM:-1}" != 0 ] && [ -x "$LOOM_HOST_DIR/gufo-loom-helper" ] && [ -d "$LOOM_HOST_DIR/package" ]; then
  MOUNTS+=(-v "$LOOM_HOST_DIR:/opt/gufo/loom:ro")
  SHM=(--shm-size "${GUFO_SHM_SIZE:-20g}")
fi

# Bind every absolute symlink target that leaves MODEL_DIR at its original
# path, so links like /models/qwen4-35b/MTP -> /mnt/.../gufo-drafts/...
# resolve inside the container (docker does not follow them otherwise).
# Both the literal and the fully resolved target dirs are bound: HF snapshot
# links point through intermediate symlink dirs (snapshots/<rev>/<variant>/
# -> blobs/sha256/...) that must all exist inside the container.
declare -A LINK_TARGETS=()
while IFS= read -r -d '' link; do
  literal=$(readlink "$link" 2>/dev/null || true)
  resolved=$(readlink -f "$link" 2>/dev/null || true)
  for target in "$literal" "$resolved"; do
    [ -n "$target" ] || continue
    case $target in /*) ;; *) continue ;; esac
    case $target in "$MODEL_DIR"/*) continue ;; esac
    [ -e "$target" ] || continue
    dir=$target
    [ -d "$target" ] || dir=$(dirname "$target")
    LINK_TARGETS[$dir]=1
  done
done < <(find "$MODEL_DIR" -type l -print0 2>/dev/null)
for dir in "${!LINK_TARGETS[@]}"; do
  MOUNTS+=(-v "$dir:$dir:ro")
done

ENV_VARS=(-e GUFO_KIND="$KIND" -e PORT=8900)

# Pass through optional model-location/serving overrides from the host.
for var in GUFO_MODEL GUFO_MTP GUFO_DFLASH GUFO_CONTEXT GUFO_EFFORT GUFO_SERVED_NAME \
           GUFO_CACHE_DIR GUFO_CACHE_BYTES GUFO_PREFILL_TILE GUFO_PREFILL_CHUNK; do
  [ -n "${!var:-}" ] && ENV_VARS+=(-e "$var=${!var}")
done

if [ "$NPU" = 1 ]; then
  [ "$NPU_BUILT" = on ] || {
    echo "image $IMAGE has no NPU support;" >&2
    echo "rebuild with scripts/docker-build.sh and answer yes to the NPU question" >&2
    exit 1
  }
  [ -e /dev/accel/accel0 ] || { echo "/dev/accel/accel0 not found: no usable NPU on this machine" >&2; exit 1; }
  if XRT_FOUND=$(find_xrt_lib); then
    XRT_DIR=$XRT_FOUND
  else
    echo "XRT runtime not found (need lib/libxrt_core.so.2 in /opt/xilinx/xrt or /usr/local; set XRT_DIR)" >&2
    exit 1
  fi
  DEVICES+=(--device /dev/accel/accel0)
  MOUNTS+=(-v "$XRT_DIR:/opt/xilinx/xrt:ro")
  if [ -x "$FABRIC" ]; then
    if fabric_held; then
      echo "fabric clock already held; leaving it alone"
      ENV_VARS+=(-e GUFO_NPU=1)
    elif sudo -n "$FABRIC" hold >/dev/null 2>&1; then
      FABRIC_HELD=1
      ENV_VARS+=(-e GUFO_NPU=1)
    else
      echo "WARNING: could not pin the GPU fabric clock (need sudo);" >&2
      echo "         run: sudo tools/npu/fabric-clock.sh hold" >&2
      echo "         running without the NPU" >&2
      ENV_VARS+=(-e GUFO_NPU=0)
    fi
  else
    ENV_VARS+=(-e GUFO_NPU=1)
  fi
  trap release_fabric EXIT
elif [ "$NPU_EXPLICIT" = 1 ]; then
  # Explicitly off: best-effort release of a leftover hold, never blocking.
  if fabric_held && sudo -n "$FABRIC" release >/dev/null 2>&1; then
    echo "fabric clock released"
  fi
fi

TTY=()
{ [ -t 0 ] && [ -t 1 ]; } && TTY=(-it)

set +e
docker run --rm "${TTY[@]}" \
  "${ULIMITS[@]}" \
  "${SHM[@]}" \
  -p "$PORT:8900" \
  "${MOUNTS[@]}" \
  "${DEVICES[@]}" \
  "${ENV_VARS[@]}" \
  "$IMAGE" "$@"
RC=$?
set -e
exit "$RC"
