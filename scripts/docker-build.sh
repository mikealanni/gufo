#!/usr/bin/env bash
# Build the gufo Docker image; model weights stay on the host, never in the image.
#
# Shows the supported model catalog, downloads the selection into
# ${GUFO_MODEL_DIR:-$HOME/models} (resumable, one progress bar per file) and
# then builds the image. Mount the directory read-only with scripts/docker-run.sh.
# Re-running skips files that are already complete.
#
# Usage:
#   scripts/docker-build.sh                 interactive selection
#   scripts/docker-build.sh --models LIST   LIST: numbers, ids, 'a' (all) or 'none'; no prompt
#   scripts/docker-build.sh --npu           build the NPU variant without prompting
#   scripts/docker-build.sh --no-build      download models only
#
# Env: GUFO_MODEL_DIR, IMAGE (default gufo:latest), HF_BASE, GUFO_DOCKER_FLAGS,
#      GUFO_NPU (0/1, skips the NPU question),
#      XRT_DIR (auto-detected: /opt/xilinx/xrt, then /usr/local)
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(dirname "$SCRIPT_DIR")
MODEL_DIR=${GUFO_MODEL_DIR:-$HOME/models}
IMAGE=${IMAGE:-gufo:latest}
HF_BASE=${HF_BASE:-https://huggingface.co}
XRT_DIR=${XRT_DIR:-/opt/xilinx/xrt}

# id | label | destination under $MODEL_DIR | repo[@rev]=path entries (';' separated).
# Destinations and filenames mirror docs/models/*/README.md and the container
# entrypoint (scripts/docker-entrypoint.sh); keep all three in sync. The
# Flash-Next revision is the one qualified by docs/models/qwen3.8-flash-next;
# upstream re-sharded UD-IQ4_XS to four files on main.
CATALOG=(
  "flash-next|Qwen3.8 Flash-Next UD-IQ4_XS (3 shards) + shared MTP|qwen3.8-flash-next|unsloth/Qwen3.8-Flash-Next-GGUF@38bb39ee97821de2c9009abb7e93950eec396e66=UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf;unsloth/Qwen3.8-Flash-Next-GGUF@38bb39ee97821de2c9009abb7e93950eec396e66=UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00002-of-00003.gguf;unsloth/Qwen3.8-Flash-Next-GGUF@38bb39ee97821de2c9009abb7e93950eec396e66=UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00003-of-00003.gguf;unsloth/Qwen3.8-Flash-Next-GGUF@38bb39ee97821de2c9009abb7e93950eec396e66=MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"
  "27b|Qwen3.8-27B UD-Q4_K_XL + DFlash2 draft|qwen3.8-27b|unsloth/Qwen3.8-27B-GGUF=Qwen3.8-27B-UD-Q4_K_XL.gguf;z-lab/Qwen3.8-27B-DFlash2-GGUF=Qwen3.8-27B-DFlash2-Q4_K_M.gguf"
  "35b|Qwen3.6-35B-A3B UD-Q4_K_XL (embedded MTP)|qwen3.6-35b|unsloth/Qwen3.6-35B-A3B-MTP-GGUF=Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"
  "qwen4-35b|Qwen4-35B-A3B UD-Q4_K_XL (2 shards) + MTP sidecar|qwen4-35b|unsloth/Qwen4-35B-A3B-GGUF=UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf;unsloth/Qwen4-35B-A3B-GGUF=UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf;unsloth/Qwen4-35B-A3B-GGUF=MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"
  "ling32|Ling 3.2 Air Q4_K_M (3 shards, embedded MTP)|ling-3.2|bartowski/Ling-3.2-air-GGUF=Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00001-of-00003.gguf;bartowski/Ling-3.2-air-GGUF=Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00002-of-00003.gguf;bartowski/Ling-3.2-air-GGUF=Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00003-of-00003.gguf"
)

usage() {
  cat <<'EOF'
Build the gufo Docker image; model weights stay on the host, never in the image.

Shows the supported model catalog, downloads the selection into
${GUFO_MODEL_DIR:-$HOME/models} (resumable, one progress bar per file), asks
about NPU prefill and then builds the image. Mount the directory read-only
with scripts/docker-run.sh. Re-running skips files that are already complete.

Usage:
  scripts/docker-build.sh                 interactive selection
  scripts/docker-build.sh --models LIST   LIST: numbers, ids, 'a' (all) or 'none'; no prompt
  scripts/docker-build.sh --npu           build the NPU variant without prompting
  scripts/docker-build.sh --no-build      download models only

Env: GUFO_MODEL_DIR, IMAGE (default gufo:latest), HF_BASE, GUFO_DOCKER_FLAGS,
     GUFO_NPU (0/1, skips the NPU question), XRT_DIR (default /opt/xilinx/xrt)
EOF
}

record_field() { printf '%s' "$1" | cut -d'|' -f"$2"; }

# Prints "url|dest" per file of a catalog record.
model_files() {
  local rec=$1 dest entry repo path rev
  dest=$(record_field "$rec" 3)
  IFS=';' read -ra entries <<< "$(record_field "$rec" 4)"
  for entry in "${entries[@]}"; do
    repo=${entry%%=*}
    path=${entry#*=}
    rev=main
    case "$repo" in
      *@*) rev=${repo#*@}; repo=${repo%%@*} ;;
    esac
    printf '%s\n' "$HF_BASE/$repo/resolve/$rev/$path|$MODEL_DIR/$dest/$path"
  done
}

find_rec() {
  local rec
  for rec in "${CATALOG[@]}"; do
    if [ "$(record_field "$rec" 1)" = "$1" ]; then printf '%s' "$rec"; return 0; fi
  done
  return 1
}

remote_size() {
  curl -sfIL --max-time 10 "$1" 2>/dev/null |
    awk 'tolower($1) ~ /^content-length:/ { v = $2 + 0 } END { if (v > 0) print v }'
}

human() {
  awk -v b="$1" 'BEGIN {
    split("B KiB MiB GiB TiB", u, " "); i = 1
    while (b >= 1024 && i < 5) { b /= 1024; i++ }
    printf (b >= 10 || i <= 2) ? "%.0f %s" : "%.1f %s", b, u[i]
  }'
}

# Fills SIZE[i], STATUS[i] for every catalog entry.
scan_catalog() {
  local i rec url dest total npresent nfiles size
  for i in "${!CATALOG[@]}"; do
    rec=${CATALOG[$i]}
    total=0 npresent=0 nfiles=0
    while IFS='|' read -r url dest; do
      nfiles=$((nfiles + 1))
      [ -s "$dest" ] && npresent=$((npresent + 1))
      size=$(remote_size "$url" || true)
      total=$((total + ${size:-0}))
    done < <(model_files "$rec")
    SIZE[$i]=$total
    if [ "$npresent" -eq "$nfiles" ]; then STATUS[$i]=done
    elif [ "$npresent" -gt 0 ]; then STATUS[$i]=partial
    else STATUS[$i]=-
    fi
  done
}

print_menu() {
  local i rec id label
  echo
  echo "Model catalog (downloads into $MODEL_DIR, mounted read-only at runtime):"
  echo
  for i in "${!CATALOG[@]}"; do
    rec=${CATALOG[$i]}
    id=$(record_field "$rec" 1)
    label=$(record_field "$rec" 2)
    if [ "${SIZE[$i]}" -gt 0 ]; then
      printf '%2d) %-10s %-56s %9s  [%s]\n' "$((i + 1))" "$id" "$label" "$(human "${SIZE[$i]}")" "${STATUS[$i]}"
    else
      printf '%2d) %-10s %-56s %9s  [%s]\n' "$((i + 1))" "$id" "$label" "?" "${STATUS[$i]}"
    fi
  done
  echo
}

SELECTED=()

# Accepts numbers (menu order), catalog ids, 'a' (all) and 'none'/'s' (skip).
parse_selection() {
  local raw=$1 tok n rec
  SELECTED=()
  raw=${raw//,/ }
  read -ra toks <<< "$raw"
  for tok in "${toks[@]}"; do
    case "$tok" in
      a | A | all)
        for rec in "${CATALOG[@]}"; do SELECTED+=("$(record_field "$rec" 1)"); done
        ;;
      '' | s | S | none | skip) ;;
      *[!0-9]*)
        rec=$(find_rec "$tok" 2>/dev/null) || { echo "unknown model: $tok" >&2; return 1; }
        SELECTED+=("$(record_field "$rec" 1)")
        ;;
      *)
        n=$((10#$tok))
        [ "$n" -ge 1 ] && [ "$n" -le "${#CATALOG[@]}" ] || { echo "selection out of range: $tok" >&2; return 1; }
        SELECTED+=("$(record_field "${CATALOG[$((n - 1))]}" 1)")
        ;;
    esac
  done
}

download_model() {
  local rec=$1 url dest part
  while IFS='|' read -r url dest; do
    if [ -s "$dest" ]; then
      echo "  = $(basename "$dest") (already present)"
      continue
    fi
    mkdir -p "$(dirname "$dest")"
    part="$dest.part"
    echo "  > $(basename "$dest")"
    if ! curl -fL --progress-bar --retry 3 -C - -o "$part" "$url"; then
      rm -f "$part"
      echo "download failed: $url" >&2
      return 1
    fi
    mv "$part" "$dest"
  done < <(model_files "$rec")
}

find_xrt() {
  local cand
  for cand in ${XRT_DIR:+$XRT_DIR} /opt/xilinx/xrt /usr/local; do
    if [ -f "$cand/include/xrt/xrt_bo.h" ] && [ -f "$cand/lib/libxrt_core.so.2" ]; then
      printf '%s' "$cand"
      return 0
    fi
  done
  return 1
}

DO_BUILD=1
MODELS_ARG=
NPU_FLAG=
while [ $# -gt 0 ]; do
  case $1 in
    --models) MODELS_ARG=${2:?--models needs a value}; shift ;;
    --npu) NPU_FLAG=1 ;;
    --no-build) DO_BUILD=0 ;;
    -h | --help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage; exit 1 ;;
  esac
  shift
done

command -v docker >/dev/null 2>&1 || { echo "docker not found in PATH" >&2; exit 1; }
command -v curl >/dev/null 2>&1 || { echo "curl not found in PATH" >&2; exit 1; }

declare -A SIZE=() STATUS=()
scan_catalog

if [ -n "$MODELS_ARG" ] || [ -n "${GUFO_MODELS:-}" ]; then
  parse_selection "${MODELS_ARG:-$GUFO_MODELS}" || exit 1
elif [ -t 0 ]; then
  while true; do
    print_menu
    read -rp '> selection (numbers or ids, "a" = all, Enter = skip): ' sel
    parse_selection "$sel" && break
  done
else
  echo "non-interactive shell without --models/GUFO_MODELS: skipping model downloads" >&2
fi

if [ ${#SELECTED[@]} -gt 0 ]; then
  echo "Downloading ${#SELECTED[@]} model(s) into $MODEL_DIR ..."
  for id in "${SELECTED[@]}"; do
    echo "[$id]"
    download_model "$(find_rec "$id")"
  done
else
  echo "No models selected; skipping downloads."
fi

if [ "$DO_BUILD" = 1 ]; then
  NPU=${GUFO_NPU:-}
  if [ -z "$NPU" ] && [ -n "$NPU_FLAG" ]; then NPU=1; fi
  if [ -z "$NPU" ] && [ -t 0 ]; then
    read -rp '> enable XDNA2 NPU prefill? [y/N]: ' ans
    case "$ans" in y | Y | yes) NPU=1 ;; *) NPU=0 ;; esac
  fi
  NPU=${NPU:-0}
  if [ "$NPU" = 1 ]; then
    if XRT_FOUND=$(find_xrt); then
      XRT_DIR=$XRT_FOUND
    else
      echo "WARNING: no XRT prefix found (need include/xrt/xrt_bo.h + lib/libxrt_core.so.2 in" >&2
      echo "         /opt/xilinx/xrt or /usr/local, or set XRT_DIR); building the GPU-only image" >&2
      NPU=0
    fi
  fi

  BUILD_ARGS=()
  if [ "$NPU" = 1 ]; then
    BUILD_ARGS+=(--build-context "xrt=$XRT_DIR" --target runtime-npu)
    echo "Building $IMAGE (NPU variant) ..."
  else
    echo "Building $IMAGE (GPU) ..."
  fi
  # shellcheck disable=SC2086
  docker build ${GUFO_DOCKER_FLAGS:-} "${BUILD_ARGS[@]}" -t "$IMAGE" -f "$REPO_ROOT/Dockerfile" "$REPO_ROOT"
  echo
  echo "Done. Serve it with:"
  echo "  scripts/docker-run.sh flash-next    # or 27b, 35b, qwen4-35b, ling32"
  [ "$NPU" = 1 ] && echo "NPU variant: run it with GUFO_NPU=1 (or answer yes) to pin the GPU fabric clock."
else
  echo "Done (build skipped)."
fi
