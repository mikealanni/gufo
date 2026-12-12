#!/usr/bin/env bash
# Serve a Qwen model with speculative decoding and, when set up, the NPU.
#
# GUFO_KIND selects the model family (default flash-next):
#   flash-next  Qwen3.8 Flash-Next UD-IQ4_XS, DFlash2 draft (or MTP sidecar), two-bank NPU prefill
#   27b         Qwen3.8-27B, DFlash2 and/or MTP
#   35b         Qwen3.6-35B-A3B, embedded MTP head and/or DFlash2
#   qwen4-35b   Qwen4-35B-A3B UD-Q4_K_XL, MTP sidecar or built-in head (GUFO_MTP), two-bank NPU prefill, card sampling
#               GUFO_MODEL: UD-Q4_K_XL shard 1 paired with the Q8_0 n-gram table shard (UD-Q8_K_XL ...-00002-of-00002.gguf renamed to the Q4_K_XL shard 2);
#               the default MTP head is the Q8_0 sidecar at ~/models/qwen4-mtp/mtp-Qwen4-35B-A3B-Q8_0.gguf
#   glm         GLM-5.3-Flash AJ-IQ2_XXS, DFlash2 draft, two-bank NPU prefill
#   ling32      Ling 3.2 Air Q4_K_M, hybrid KDA/MLA engine, MTP (GUFO_SPEC=off disables), NPU prefill
#
# Required: GUFO_MODEL = the GGUF (for flash-next the first shard, ...-00001-of-00003.gguf)
# Optional: GUFO_MTP_CODE (qwen4-35b: second MTP GGUF for tool/code requests), GUFO_MTP (flash-next: shared Q8_0 sidecar; qwen4-35b: its Q8_0 MTP GGUF, or "builtin" for the head inside the checkpoint; 27b: MTP GGUF; 35b: "embedded" by default),
#           GUFO_DFLASH (DFlash2 draft GGUF. qwen4-35b: with GUFO_SPEC=auto and the MTP sidecar the server picks per request (default is MTP only), defaulting to ~/models/qwen4-dflash2-bf16/Qwen4-35B-A3B-DFlash2-Q8_0.gguf;
#                        flash-next uses it alone when set, unless GUFO_FN_SPEC=mtp;
#                        27b/35b: with an MTP head the server picks per request),
#           GUFO_PREFILL_CHUNK (default 8192; the pass size while another request is decoding or waiting),
#           GUFO_BIN, PORT, JOBS, GUFO_CONTEXT (default 131072 for flash-next, 262144 for 27b and 35b), GUFO_EFFORT,
#           GUFO_CACHE_DIR, GUFO_CACHE_BYTES, GUFO_LOG, GUFO_PREFILL_TILE (default 16384; 24576 is faster for 24K+ prompts, +6 GB RAM),
#           GUFO_TWO_BANK (default 1; 0 turns the two-bank NPU prefill off)
# NPU build: GUFO_NPU=0 forces GPU-only; XRT_DIR (default /opt/xilinx/xrt) holds the XRT libraries.
#            The NPU is used only while `tools/npu/fabric-clock.sh status` reports held
#            (sudo tools/npu/fabric-clock.sh hold).
set -euo pipefail

GUFO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
KIND=${GUFO_KIND:-flash-next}
case "$KIND" in
  flash-next) SERVED_NAME="Qwen3.8 Flash Next"; DEFAULT_CONTEXT=131072 ;;
  27b) SERVED_NAME="Qwen3.8 27B"; DEFAULT_CONTEXT=262144 ;;
  35b) SERVED_NAME="Qwen3.6 35B-A3B"; DEFAULT_CONTEXT=262144 ;;
  qwen4-35b) SERVED_NAME="Qwen4 35B-A3B"; DEFAULT_CONTEXT=262144 ;;
  glm) SERVED_NAME="GLM-5.3 Flash"; DEFAULT_CONTEXT=131072 ;;
  ling32) SERVED_NAME="Ling 3.2 Air"; DEFAULT_CONTEXT=262144 ;;
  *) echo "GUFO_KIND must be flash-next, 27b, 35b, qwen4-35b, glm or ling32 (got: $KIND)" >&2; exit 1 ;;
esac
GUFO_BIN=${GUFO_BIN:-}
if [ -z "$GUFO_BIN" ]; then
  for candidate in "$GUFO_DIR/build/release/gufo" "$GUFO_DIR/result/bin/gufo"; do
    [ -x "$candidate" ] && GUFO_BIN=$candidate && break
  done
fi
[ -x "$GUFO_BIN" ] || { echo "gufo binary not found; build it or set GUFO_BIN" >&2; exit 1; }

: "${GUFO_MODEL:?set GUFO_MODEL to the model GGUF (for flash-next the first UD-IQ4_XS shard, ...-00001-of-00003.gguf)}"
[ -f "$GUFO_MODEL" ] || { echo "model not found: $GUFO_MODEL" >&2; exit 1; }

PORT=${PORT:-8900}
JOBS=${JOBS:-2}
# One executor serves every GLM session, so more than one job only queues.
[ "$KIND" = glm ] && JOBS=${JOBS_GLM:-1}
# Concurrent decode is not characterized on Qwen4-35B-A3B yet.
[ "$KIND" = qwen4-35b ] && JOBS=${JOBS_QWEN4:-2}
CONTEXT=${GUFO_CONTEXT:-$DEFAULT_CONTEXT}
# The two-bank NPU prefill wants whole 16384-token passes.
DEFAULT_CHUNK=8192
[ "$KIND" = qwen4-35b ] && DEFAULT_CHUNK=16384
MTP=${GUFO_MTP:-}
MTP_CODE=${GUFO_MTP_CODE:-}
DFLASH=${GUFO_DFLASH:-}

export LD_LIBRARY_PATH="${ROCM_PATH:-/opt/rocm}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# GUFO_PREFILL_TILE=24576 (two 12288-token banks) prefills prompts of 24K tokens and
# more about 2.7% faster than 16384 but needs about 6 GB more RAM.
export GUFO_PREFILL_TILE=${GUFO_PREFILL_TILE:-16384}

NPU_ENV=()
# Block-sparse attention keeps 27b / 35b prefill and decode nearly flat with depth
# (approximate; GUFO_SPARSE=0 restores exact dense attention).
SPARSE_ENV=()
if [ "$KIND" != flash-next ] && [ "$KIND" != qwen4-35b ] && [ "$KIND" != glm ] && [ "${GUFO_SPARSE:-1}" != 0 ]; then
  SPARSE_ENV=(GUFO_QWEN_SPARSE_ATTN=1)
fi
if [ "${GUFO_NPU:-1}" != 0 ] && [ -e /dev/accel/accel0 ] && [ -d "$GUFO_DIR/tools/npu" ]; then
  XRT_DIR=${XRT_DIR:-/opt/xilinx/xrt}
  if ! "$GUFO_DIR/tools/npu/fabric-clock.sh" status > /dev/null 2>&1; then
    echo "WARNING: GPU fabric clock not held (sudo $GUFO_DIR/tools/npu/fabric-clock.sh hold): running without the NPU." >&2
  else
    NPU_ENV=(GUFO_NPU_DIR="$GUFO_DIR/tools/npu")
    # Flash-Next: two-bank prefill with the whole projections on the NPU (about
    # +17%, not bit-identical to the single-bank path; see docs/NPU.md). The 27B
    # and 35B-A3B share each projection between the GPU and the NPU instead.
    if { [ "$KIND" = flash-next ] || [ "$KIND" = qwen4-35b ]; } && [ "${GUFO_TWO_BANK:-1}" != 0 ]; then
      NPU_ENV+=(GUFO_TWO_BANK=1 GUFO_NPU_WHOLE=1)
    fi
    export LD_LIBRARY_PATH="$XRT_DIR/lib:$LD_LIBRARY_PATH"
  fi
fi

if pgrep -f "^$GUFO_BIN serve" > /dev/null; then
  echo "gufo is already running" >&2
  exit 1
fi

CACHE_DIR=${GUFO_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/gufo/snapshots}
CACHE_BYTES=${GUFO_CACHE_BYTES:-34359738368}
LOG=${GUFO_LOG:-${XDG_CACHE_HOME:-$HOME/.cache}/gufo/gufo.log}
mkdir -p "$CACHE_DIR" "$(dirname "$LOG")"
[ -f "$LOG" ] && [ "$(stat -c%s "$LOG")" -gt 104857600 ] && mv -f "$LOG" "$LOG.1"

SPEC=()
if [ "$KIND" = glm ]; then
  if [ -n "$DFLASH" ] && [ -f "$DFLASH" ]; then
    SPEC=(--speculative dflash2 --dflash-model "$DFLASH")
  else
    echo "WARNING: no DFlash2 draft (set GUFO_DFLASH): running without the drafter." >&2
  fi
elif [ "$KIND" = ling32 ]; then
  # Ling's own MTP layer drafts 2 tokens per round for plain greedy requests
  # (LING_MTP_DRAFTS changes the count; sampled requests decode normally).
  [ "${GUFO_SPEC:-}" != off ] && SPEC=(--speculative mtp --mtp-model embedded)
elif [ "$KIND" = qwen4-35b ]; then
  [ -z "$MTP" ] && MTP=$HOME/models/qwen4-mtp/mtp-Qwen4-35B-A3B-Q8_0.gguf
  [ "$MTP" = builtin ] && MTP=$GUFO_MODEL
  [ -z "$DFLASH" ] && [ -f "$HOME/models/qwen4-dflash2-bf16/Qwen4-35B-A3B-DFlash2-Q8_0.gguf" ] && DFLASH=$HOME/models/qwen4-dflash2-bf16/Qwen4-35B-A3B-DFlash2-Q8_0.gguf
  if [ "${GUFO_SPEC:-}" = off ]; then
    :
  elif [ -n "$MTP" ] && [ -f "$MTP" ]; then
    if [ "${GUFO_SPEC:-mtp}" = dflash2 ] && [ -n "$DFLASH" ] && [ -f "$DFLASH" ]; then
      SPEC=(--speculative dflash2 --dflash-model "$DFLASH")
    elif [ "${GUFO_SPEC:-mtp}" = auto ] && [ -n "$DFLASH" ] && [ -f "$DFLASH" ]; then
      SPEC=(--speculative auto --mtp-model "$MTP" --dflash-model "$DFLASH")
    else
      SPEC=(--speculative mtp --mtp-model "$MTP" --draft-tokens "${GUFO_DRAFT_TOKENS:-4}")
      [ -n "$MTP_CODE" ] && [ -f "$MTP_CODE" ] && SPEC+=(--mtp-code-model "$MTP_CODE")
    fi
  else
    echo "WARNING: no MTP sidecar (set GUFO_MTP to the mtp-Qwen4-35B-A3B Q8_0 GGUF): running without speculative decoding." >&2
  fi
elif [ "$KIND" = flash-next ]; then
  if [ "${GUFO_FN_SPEC:-dflash2}" = dflash2 ] && [ -n "$DFLASH" ] && [ -f "$DFLASH" ]; then
    SPEC=(--speculative dflash2 --dflash-model "$DFLASH")
  elif [ -n "$MTP" ] && [ -f "$MTP" ]; then
    SPEC=(--speculative mtp --mtp-model "$MTP")
  else
    echo "WARNING: no DFlash2 draft or MTP sidecar (set GUFO_DFLASH or GUFO_MTP): running without speculative decoding." >&2
  fi
else
  if [ "$KIND" = 35b ] && [ -z "$MTP" ]; then MTP=embedded; fi
  HAVE_MTP=0; [ -n "$MTP" ] && { [ "$MTP" = embedded ] || [ -f "$MTP" ]; } && HAVE_MTP=1
  HAVE_DFLASH=0; [ -n "$DFLASH" ] && [ -f "$DFLASH" ] && HAVE_DFLASH=1
  if [ $HAVE_MTP = 1 ] && [ $HAVE_DFLASH = 1 ]; then
    SPEC=(--speculative auto --dflash-model "$DFLASH" --mtp-model "$MTP")
  elif [ $HAVE_DFLASH = 1 ]; then
    SPEC=(--speculative dflash2 --dflash-model "$DFLASH")
  elif [ $HAVE_MTP = 1 ]; then
    SPEC=(--speculative mtp --mtp-model "$MTP")
  else
    echo "WARNING: no draft model (set GUFO_DFLASH and/or GUFO_MTP): running without speculative decoding." >&2
  fi
fi

# Qwen4-35B-A3B model card, thinking mode: temperature 1.0, top-p 0.95, top-k 20, min-p 0, presence 0;
# a presence penalty of 0-2 reduces endless repetition (0.5 here, GUFO_PRESENCE=0 is the card preset).
SAMPLING=()
if [ "$KIND" = qwen4-35b ]; then
  # The MTP draft head reads the first 65536 vocabulary rows (131072 default): +4-6% served decode, same acceptance.
  export GUFO_MTP_VOCAB=${GUFO_MTP_VOCAB:-65536}
  SAMPLING=(--temperature "${GUFO_TEMP:-1.0}" --top-p "${GUFO_TOP_P:-0.95}" --top-k "${GUFO_TOP_K:-20}"
            --min-p "${GUFO_MIN_P:-0.0}" --presence-penalty "${GUFO_PRESENCE:-0.5}")
fi

LOOM_ENV=()
LOOM_DIR=${GUFO_LOOM_DIR:-$HOME/.local/share/gufo/loom/qwen4}
LOOM_MIN_RAM_MB=${GUFO_LOOM_MIN_RAM_MB:-100000}
LOOM_RAM_MB=$(awk '/MemTotal/{print int($2/1024)}' /proc/meminfo)
if [ "$KIND" = qwen4-35b ] && [ "${GUFO_LOOM:-}" = "" ] && [ "$LOOM_RAM_MB" -lt "$LOOM_MIN_RAM_MB" ]; then
  echo "Loom prefill off: it holds a second ~33 GB copy of the weights and needs ${LOOM_MIN_RAM_MB} MB of RAM (this machine has ${LOOM_RAM_MB} MB). GUFO_LOOM=1 forces it." >&2
  GUFO_LOOM=0
fi
if [ "$KIND" = qwen4-35b ] && [ "${GUFO_LOOM:-1}" != 0 ] && [ -x "$LOOM_DIR/gufo-loom-helper" ] && [ -d "$LOOM_DIR/package" ]; then
  # Loom prefill sidecar: about +15% prefill, state carries ~1.6% higher NLL than the engine path. GUFO_LOOM=0 disables.
  LOOM_ENV=(GUFO_LOOM_SIDECAR="$LOOM_DIR/gufo-loom-helper" GUFO_LOOM_LIB="$LOOM_DIR/libloom_text_embed.so"
    GUFO_LOOM_PACKAGE="$LOOM_DIR/package" LOOM_NOELASTIC=1 LOOM_DIRECTEXPORT=1)
  if [ "${#NPU_ENV[@]}" -gt 0 ]; then
    LOOM_ENV+=(LOOM_WITH_XDNA=1 LOOM_ARENA_NODE0=1 LOOM_NPU_ELF="$LOOM_DIR/g.elf" LOOM_NPU_ELF2="$LOOM_DIR/g.elf"
      LOOM_NPU_W="$LOOM_DIR/all2_bfp.bin" LOOM_NPU_WS="$LOOM_DIR/shexp_bfp.bin")
  fi
fi

env "${NPU_ENV[@]}" "${LOOM_ENV[@]}" "${SPARSE_ENV[@]}" "$GUFO_BIN" serve llm \
  -m "$GUFO_MODEL" \
  --served-model-name "$SERVED_NAME" \
  --port "$PORT" \
  -c "$CONTEXT" \
  -n 16384 \
  -j "$JOBS" \
  --prefill-chunk "${GUFO_PREFILL_CHUNK:-$DEFAULT_CHUNK}" \
  "${SPEC[@]}" \
  --cache-disk "$CACHE_DIR" \
  --cache-disk-bytes "$CACHE_BYTES" \
  --cache-disk-staging-bytes "${GUFO_CACHE_STAGING_BYTES:-4294967296}" \
  --cache-ram-bytes "${GUFO_CACHE_RAM_BYTES:-3758096384}" \
  --reasoning-effort "${GUFO_EFFORT:-low}" \
  "${SAMPLING[@]}" \
  --log-progress \
  "$@" 2>&1 | tee -a "$LOG"
