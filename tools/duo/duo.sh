#!/usr/bin/env bash
set -euo pipefail
HERE=$(dirname "$(readlink -f "$0")")
CONFIG=${DUO_CONFIG:-$HERE/duo.json}
RUN=$HERE/run
LOG=${DUO_LOG:-$HOME/gufo.log}   # the file gufo-top.py reads
LAUNCHER=${DUO_LAUNCHER:-$HOME/run-gufo.sh}   # takes GUFO_MODEL, PORT, HOST, GUFO_LOG, GUFO_BIN and GUFO_GUARD=0
START_TIMEOUT_S=400
STOP_TIMEOUT_S=180

field() { python3 -I -c 'import json,sys; c=json.load(open(sys.argv[1])); exec("print("+sys.argv[2]+")")' "$CONFIG" "$1"; }

alive() { [ -f "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null; }

stop() {
  local pidfile pid i
  for pidfile in "$RUN"/*.pid; do
    [ -f "$pidfile" ] || continue
    pid=$(cat "$pidfile")
    if [ "$(basename "$pidfile")" != duo.pid ]; then
      pkill -TERM -g "$pid" -x gufo || true
      for i in $(seq $STOP_TIMEOUT_S); do
        pgrep -g "$pid" -x gufo >/dev/null || break
        [ "$i" = 10 ] && { pkill -TERM -g "$pid" -x gufo || true; }
        sleep 1
      done
      if pgrep -g "$pid" -x gufo >/dev/null; then
        echo "$(basename "$pidfile" .pid) did not exit; leaving it (never kill -9 a GPU process)" >&2
        continue
      fi
    fi
    kill -TERM -- "-$pid" 2>/dev/null || true
    rm -f "$pidfile"
  done
}

wrapper() {
  local dir=$RUN/bin/$1 real=${GUFO_DIR:-$HOME/gufo}/build/release/gufo extra
  extra=$(field "\" \".join(c[\"models\"][\"$1\"].get(\"args\", []))")
  mkdir -p "$dir"
  if [ -z "$extra" ]; then
    ln -sfn "$real" "$dir/gufo"
  else
    printf '#!/bin/sh\n[ "$1 $2" = "serve llm" ] && case "$*" in *--help*) ;; *) exec %s "$@" %s ;; esac\nexec %s "$@"\n' \
      "$real" "$extra" "$real" >"$dir/gufo"
    chmod +x "$dir/gufo"
  fi
  echo "$dir/gufo"
}

first() { field "int(c[\"models\"][\"$1\"].get(\"first\", False))"; }

start() {
  local main=${1:-$(field 'c["main"]')} advisor=${2:-$(field 'c["advisor"]')}
  local -a kinds=("$main")
  [ "$advisor" = none ] || [ "$advisor" = "$main" ] || kinds+=("$advisor")
  local kind
  for kind in "${kinds[@]}"; do
    [ "$(field "\"$kind\" in c[\"models\"]")" = True ] || { echo "$kind is not in $CONFIG" >&2; exit 1; }
  done
  if [ ${#kinds[@]} = 2 ] && [ "$(first "${kinds[1]}")" = 1 ]; then
    [ "$(first "${kinds[0]}")" = 0 ] || { echo "${kinds[*]}: both must start first, so they cannot run together" >&2; exit 1; }
    kinds=("${kinds[1]}" "${kinds[0]}")
  fi
  local port p
  port=$(field 'c["port"]')
  for p in $port $(for kind in "${kinds[@]}"; do field "c[\"models\"][\"$kind\"][\"port\"]"; done); do
    if (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null; then
      echo "port $p is in use (stop whatever holds it, or run: $0 stop)" >&2
      exit 1
    fi
  done
  if pgrep -x gufo >/dev/null; then
    echo "a gufo server is already running; stop it first" >&2
    exit 1
  fi
  mkdir -p "$RUN"
  # Keeps the servers out of swap: a swapped-out model answers several times slower.
  local -a scope=()
  if [ "${DUO_NOSWAP:-1}" = 1 ] && systemd-run --user --scope -q -p MemorySwapMax=0 true 2>/dev/null; then
    scope=(systemd-run --user --scope -q -p MemorySwapMax=0)
  fi
  local mport second=0 bin line i
  for kind in "${kinds[@]}"; do
    mport=$(field "c[\"models\"][\"$kind\"][\"port\"]")
    bin=$(wrapper "$kind")
    local -a env_args=(GUFO_GUARD=0 "GUFO_MODEL=$kind" "PORT=$mport" HOST=127.0.0.1 "GUFO_LOG=$LOG"
      "GUFO_BIN=$bin" "GUFO_QWEN4_BIN=$bin" "GUFO_INKLING_BIN=$bin")
    while IFS= read -r line; do [ -n "$line" ] && env_args+=("${line/=\~\//=$HOME/}"); done \
      < <(field "\"\\n\".join(f\"{k}={v}\" for k, v in c[\"models\"][\"$kind\"].get(\"env\", {}).items())")
    [ $second = 1 ] && env_args+=(FORCE=1)
    env "${env_args[@]}" setsid "${scope[@]}" "$LAUNCHER" >"$RUN/$kind.out" 2>&1 &
    echo $! >"$RUN/$kind.pid"
    echo "loading $kind..."
    for i in $(seq $START_TIMEOUT_S); do
      curl -sf -m2 "http://127.0.0.1:$mport/health" >/dev/null && break
      if grep -q ram_cache_refused "$RUN/$kind.out" || ! alive "$RUN/$kind.pid" || [ "$i" = $START_TIMEOUT_S ]; then
        echo "$kind did not start; see $RUN/$kind.out" >&2
        stop
        exit 1
      fi
      sleep 1
    done
    second=1
  done
  if [ "${DUO_WARMUP:-1}" = 1 ] && [ ${#kinds[@]} = 2 ]; then
    echo "warming up (a few minutes; DUO_WARMUP=0 skips it)..."
    python3 "$HERE/warmup.py" "$CONFIG" "${kinds[@]}" || echo "warm-up failed; the first prompts may be slow" >&2
  fi
  setsid python3 "$HERE/duo.py" "$CONFIG" "$main" "$advisor" >"$RUN/duo.out" 2>&1 &
  echo $! >"$RUN/duo.pid"
  for i in $(seq 20); do
    curl -sf -m2 "http://127.0.0.1:$port/jev-guard/status" >/dev/null && break
    sleep 1
  done
  local gtt
  gtt=$(awk '{printf "%.1f", $1/1073741824}' /sys/class/drm/card*/device/mem_info_gtt_used | head -1)
  echo "ready on :$port  ($(awk '/MemAvailable/{printf "%.1f", $2/1048576}' /proc/meminfo) GiB free, GPU memory $gtt GiB). In opencode: /jev switch ${main}-duo, ${advisor}-duo, or a plain name to leave duo"
}

# start, then stay in the terminal with the logs, like a plain gufo; Ctrl-C stops both models.
follow() {
  local tail_pid="" router
  trap 'kill $tail_pid 2>/dev/null || true; stop; exit 0' INT TERM HUP
  start "$@"
  router=$(cat "$RUN/duo.pid")
  touch "$HERE/duo.log"
  tail -q -n 0 -F "$LOG" "$HERE/duo.log" &
  tail_pid=$!
  echo "following $LOG (Ctrl-C stops both models)"
  # The router going away means duo was stopped or switched from elsewhere: leave the servers to that.
  while kill -0 "$router" 2>/dev/null; do sleep 2 & wait $! || true; done
  kill $tail_pid 2>/dev/null || true
  echo "duo ended"
}

case "${1:-}" in
  run) follow "${2:-}" "${3:-}" ;;
  start) start "${2:-}" "${3:-}" ;;
  stop) stop ;;
  *) echo "usage: $0 run|start [main] [advisor|none] | stop" >&2; exit 1 ;;
esac
