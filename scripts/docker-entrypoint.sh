#!/usr/bin/env bash
# Container entrypoint: serve a gufo model from the read-only /models mount.
#
# GUFO_KIND selects the model (default flash-next):
#   flash-next  27b  35b  qwen4-35b  ling32
# GUFO_MODEL overrides the choice with an explicit GGUF path under /models
# (GUFO_MTP / GUFO_DFLASH optionally add drafter paths). Extra arguments are
# appended to `gufo serve llm`.
#
# Env: PORT (container side, 8900), GUFO_HOST (bind address, default
#      0.0.0.0 so published ports work), JOBS, GUFO_CONTEXT, GUFO_EFFORT,
#      GUFO_CACHE_DIR, GUFO_CACHE_BYTES, GUFO_SERVED_NAME, GUFO_NPU (0/1),
#      GUFO_LOOM (0 turns the qwen4-35b Loom prefill sidecar off),
#      GUFO_NPU_DIR (defaults to /opt/gufo/tools/npu in NPU images)
set -euo pipefail

KIND=${GUFO_KIND:-flash-next}
PORT=${PORT:-8900}
JOBS=${JOBS:-2}
MODELS=${GUFO_MODELS_DIR:-/models}
CACHE_DIR=${GUFO_CACHE_DIR:-/var/cache/gufo}
mkdir -p "$CACHE_DIR"

SPEC=()
SAMPLING=()
DEFAULT_CHUNK=8192

# Qwen4's MTP head reads a fixed-vocab table; run-gufo.sh exports the same.
if [ "$KIND" = qwen4-35b ]; then export GUFO_MTP_VOCAB=${GUFO_MTP_VOCAB:-65536}; fi

if [ -n "${GUFO_MODEL:-}" ]; then
  MODEL=$GUFO_MODEL
  SERVED=${GUFO_SERVED_NAME:-$(basename "$MODEL" .gguf)}
  if [ -n "${GUFO_DFLASH:-}" ] && [ -f "$GUFO_DFLASH" ]; then
    SPEC=(--speculative dflash2 --dflash-model "$GUFO_DFLASH")
  elif [ -n "${GUFO_MTP:-}" ]; then
    SPEC=(--speculative mtp --mtp-model "$GUFO_MTP")
  fi
else
  case "$KIND" in
    flash-next)
      SERVED="Qwen3.8 Flash Next"
      MODEL=$MODELS/qwen3.8-flash-next/UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf
      MTP=$MODELS/qwen3.8-flash-next/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf
      [ -f "$MTP" ] && SPEC=(--speculative mtp --mtp-model "$MTP")
      ;;
    27b)
      SERVED="Qwen3.8 27B"
      MODEL=$MODELS/qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf
      DRAFT=$MODELS/qwen3.8-27b/Qwen3.8-27B-DFlash2-Q4_K_M.gguf
      export GUFO_QWEN_SPARSE_ATTN=${GUFO_QWEN_SPARSE_ATTN:-1}
      [ -f "$DRAFT" ] && SPEC=(--speculative dflash2 --dflash-model "$DRAFT")
      ;;
    35b)
      SERVED="Qwen3.6 35B-A3B"
      MODEL=$MODELS/qwen3.6-35b/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
      export GUFO_QWEN_SPARSE_ATTN=${GUFO_QWEN_SPARSE_ATTN:-1}
      SPEC=(--speculative mtp --mtp-model embedded)
      ;;
    qwen4-35b)
      SERVED="Qwen4 35B-A3B"
      MODEL=$MODELS/qwen4-35b/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
      MTP=$MODELS/qwen4-35b/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf
      DEFAULT_CHUNK=16384
      SAMPLING=(--temperature 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.5)
      [ -f "$MTP" ] && SPEC=(--speculative mtp --mtp-model "$MTP")
      ;;
    ling32)
      SERVED="Ling 3.2 Air"
      MODEL=$MODELS/ling-3.2/Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00001-of-00003.gguf
      SPEC=(--speculative mtp --mtp-model embedded)
      ;;
    *)
      echo "GUFO_KIND must be flash-next, 27b, 35b, qwen4-35b or ling32 (got: $KIND)" >&2
      exit 1
      ;;
  esac
fi

if [ -z "${SERVED:-}" ]; then SERVED=$(basename "$MODEL" .gguf); fi

if [ ! -f "$MODEL" ]; then
  echo "model not found: $MODEL" >&2
  echo "download it with scripts/docker-build.sh on the host, or place it under $MODELS" >&2
  exit 1
fi

NPU_DIR=${GUFO_NPU_DIR:-/opt/gufo/tools/npu}
if [ "${GUFO_NPU:-0}" != 0 ] && [ -e /dev/accel/accel0 ] && [ -d "$NPU_DIR" ]; then
  export GUFO_NPU_DIR="$NPU_DIR"
  if [ -d /opt/xilinx/xrt/lib ]; then
    export LD_LIBRARY_PATH="/opt/xilinx/xrt/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
  # Flash-Next and Qwen4 share each projection between the GPU and the NPU
  # in two lock-step banks; the other kinds keep the single-bank path.
  case "$KIND" in
    flash-next | qwen4-35b) export GUFO_TWO_BANK=1 GUFO_NPU_WHOLE=1 ;;
  esac
fi

# Loom prefill sidecar for qwen4-35b: the host directory prepared with
# tools/loom/README.md is mounted at /opt/gufo/loom by scripts/docker-run.sh.
# About +25% prefill; it holds a second ~33 GB view of the weights, so it needs
# 100 GB of RAM. GUFO_LOOM=0 turns it off.
LOOM_ENV=()
LOOM_DIR=${GUFO_LOOM_DIR:-/opt/gufo/loom}
LOOM_RAM_MB=$(awk '/MemTotal/{print int($2/1024)}' /proc/meminfo)
if [ "$KIND" = qwen4-35b ] && [ "${GUFO_LOOM:-1}" != 0 ] && [ -x "$LOOM_DIR/gufo-loom-helper" ] && [ -d "$LOOM_DIR/package" ]; then
  if [ "$LOOM_RAM_MB" -lt "${GUFO_LOOM_MIN_RAM_MB:-100000}" ] && [ -z "${GUFO_LOOM:-}" ]; then
    echo "Loom prefill off: needs ${GUFO_LOOM_MIN_RAM_MB:-100000} MB of RAM (this container sees ${LOOM_RAM_MB} MB). GUFO_LOOM=1 forces it." >&2
  else
    LOOM_ENV=(GUFO_LOOM_SIDECAR="$LOOM_DIR/gufo-loom-helper" GUFO_LOOM_LIB="$LOOM_DIR/libloom_text_embed.so"
      GUFO_LOOM_PACKAGE="$LOOM_DIR/package" LOOM_NOELASTIC=1 LOOM_DIRECTEXPORT=1)
    if [ -n "${GUFO_NPU_DIR:-}" ] && [ -f "$LOOM_DIR/g.elf" ]; then
      LOOM_ENV+=(LOOM_WITH_XDNA=1 LOOM_ARENA_NODE0=1 LOOM_NPU_ELF="$LOOM_DIR/g.elf" LOOM_NPU_ELF2="$LOOM_DIR/g.elf"
        LOOM_NPU_W="$LOOM_DIR/all2_bfp.bin" LOOM_NPU_WS="$LOOM_DIR/shexp_bfp.bin")
    fi
  fi
fi

CONTEXT=${GUFO_CONTEXT:-$([ "$KIND" = flash-next ] && echo 131072 || echo 262144)}

# Mirror scripts/run-gufo.sh: the two-bank NPU prefill runs 16384-token tiles.
export GUFO_PREFILL_TILE=${GUFO_PREFILL_TILE:-16384}

exec env "${LOOM_ENV[@]}" gufo serve llm \
  -m "$MODEL" \
  --served-model-name "$SERVED" \
  --host "${GUFO_HOST:-0.0.0.0}" \
  --port "$PORT" \
  -c "$CONTEXT" \
  -n 16384 \
  -j "$JOBS" \
  --prefill-chunk "${GUFO_PREFILL_CHUNK:-$DEFAULT_CHUNK}" \
  "${SPEC[@]}" \
  --cache-disk "$CACHE_DIR" \
  --cache-disk-bytes "${GUFO_CACHE_BYTES:-34359738368}" \
  --cache-disk-staging-bytes "${GUFO_CACHE_STAGING_BYTES:-4294967296}" \
  --cache-ram-bytes "${GUFO_CACHE_RAM_BYTES:-3758096384}" \
  --reasoning-effort "${GUFO_EFFORT:-low}" \
  "${SAMPLING[@]}" \
  --log-progress \
  "$@"
