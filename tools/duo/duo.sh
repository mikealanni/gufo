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

# stop [models]: "models" leaves the router running.
stop() {
  local pidfile pid i
  for pidfile in "$RUN"/*.pid; do
    [ -f "$pidfile" ] || continue
    [ "${1:-}" = models ] && [ "$(basename "$pidfile")" = duo.pid ] && continue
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

# Sets kinds to the models of a pair, the one that must load first leading.
pair() {
  local main=$1 advisor=$2
  kinds=("$main")
  [ "$advisor" = none ] || [ "$advisor" = "$main" ] || kinds+=("$advisor")
  local kind
  for kind in "${kinds[@]}"; do
    [ "$(field "\"$kind\" in c[\"models\"]")" = True ] || { echo "$kind is not in $CONFIG" >&2; exit 1; }
  done
  if [ ${#kinds[@]} = 2 ] && [ "$(first "${kinds[1]}")" = 1 ]; then
    [ "$(first "${kinds[0]}")" = 0 ] || { echo "${kinds[*]}: both must start first, so they cannot run together" >&2; exit 1; }
    kinds=("${kinds[1]}" "${kinds[0]}")
  fi
}

# Checks that nothing is in the way of loading the pair.
prepare_launch() {
  local kind p
  for kind in "${kinds[@]}"; do
    p=$(field "c[\"models\"][\"$kind\"][\"port\"]")
    if (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null; then echo "port $p is in use" >&2; return 1; fi
  done
  if pgrep -x gufo >/dev/null; then echo "a gufo server is already running; stop it first" >&2; return 1; fi
  mkdir -p "$RUN"
  # Keeps the servers out of swap: a swapped-out model answers several times slower.
  local -a scope=()
  if [ "${DUO_NOSWAP:-1}" = 1 ] && systemd-run --user --scope -q -p MemorySwapMax=0 true 2>/dev/null; then
    scope=(systemd-run --user --scope -q -p MemorySwapMax=0)
  fi
}

# Starts one model without waiting for it; the router is not touched. Extra arguments go to its environment.
launch() {
  local kind=$1 mport bin line
  shift
  mport=$(field "c[\"models\"][\"$kind\"][\"port\"]")
  bin=$(wrapper "$kind")
  # Without free 2 MiB blocks each page of growing chat memory costs about a second of compaction.
  sudo -n /usr/local/sbin/gufo-defrag 2>/dev/null || true
  # A server that just stopped leaves tasks freeing its memory, and the launcher refuses to start beside them.
  local i
  for i in $(seq 30); do
    [ "$(ps -eo stat --no-headers | grep -c '^D')" -lt 5 ] && break
    sleep 1
  done
  local -a env_args=(GUFO_GUARD=0 "GUFO_MODEL=$kind" "PORT=$mport" HOST=127.0.0.1 "GUFO_LOG=$LOG"
    "GUFO_BIN=$bin" "GUFO_QWEN4_BIN=$bin" "GUFO_INKLING_BIN=$bin")
  while IFS= read -r line; do [ -n "$line" ] && env_args+=("${line/=\~\//=$HOME/}"); done \
    < <(field "\"\\n\".join(f\"{k}={v}\" for k, v in c[\"models\"][\"$kind\"].get(\"env\", {}).items())")
  env_args+=("$@")
  env "${env_args[@]}" setsid "${scope[@]}" "$LAUNCHER" >"$RUN/$kind.out" 2>&1 &
  echo $! >"$RUN/$kind.pid"
  echo "loading $kind..."
}

# Loads the second model of a pair. Only after the first is serving: loading both at once is far slower.
launch_second() {
  echo "requests wait until the second model has loaded"
  launch "${kinds[1]}" FORCE=1 DUO_COLOAD=1 && await_models "${kinds[1]}"
}

# Waits until the models named are serving.
await_models() {
  local kind mport i
  local -a waiting=("$@") left
  local begun=$SECONDS
  for i in $(seq $START_TIMEOUT_S); do
    left=()
    for kind in "${waiting[@]}"; do
      mport=$(field "c[\"models\"][\"$kind\"][\"port\"]")
      if curl -sf -m2 "http://127.0.0.1:$mport/health" >/dev/null; then
        echo "$kind ready ($((SECONDS - begun))s)"
      elif grep -q ram_cache_refused "$RUN/$kind.out" || ! alive "$RUN/$kind.pid"; then
        echo "$kind did not start; see $RUN/$kind.out" >&2
        return 1
      else
        left+=("$kind")
      fi
    done
    [ ${#left[@]} = 0 ] && return 0
    waiting=("${left[@]}")
    sleep 1
  done
  echo "${waiting[*]} did not start in ${START_TIMEOUT_S}s; see $RUN" >&2
  return 1
}

# Warms the advisor only: a warm-up on the answering model would hold up your first request.
warm_up() {
  [ "${DUO_WARMUP:-1}" = 1 ] && [ ${#kinds[@]} = 2 ] || return 0
  echo "warming up $1 (DUO_WARMUP=0 skips it)..."
  python3 "$HERE/warmup.py" "$CONFIG" "$1" || echo "warm-up failed; its first advice may be slow" >&2
}

start() {
  local -a kinds
  local main=${1:-$(field 'c["main"]')} advisor=${2:-$(field 'c["advisor"]')}
  pair "$main" "$advisor"
  local port i kind
  port=$(field 'c["port"]')
  if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
    echo "port $port is in use (stop whatever holds it, or run: $0 stop)" >&2
    exit 1
  fi
  prepare_launch || exit 1
  launch "${kinds[0]}" || { stop; exit 1; }
  setsid python3 "$HERE/duo.py" "$CONFIG" "$main" "$advisor" >"$RUN/duo.out" 2>&1 &
  echo $! >"$RUN/duo.pid"
  for i in $(seq 20); do
    curl -sf -m2 "http://127.0.0.1:$port/jev-guard/status" >/dev/null && break
    sleep 1
  done
  await_models "${kinds[0]}" || { stop; exit 1; }
  if [ ${#kinds[@]} = 2 ]; then
    if launch_second; then
      local other=${kinds[1]}
      [ "$other" != "$main" ] || other=${kinds[0]}
      warm_up "$other"
    elif [ "${kinds[1]}" = "$main" ]; then
      stop; exit 1
    else
      # Without its adviser the main model still serves.
      echo "running without advice from ${kinds[1]}" >&2
    fi
  fi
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
  unload) stop models ;;
  load) kinds=(); pair "${2:?}" "${3:?}"; prepare_launch && launch "${kinds[0]}" && await_models "${kinds[0]}" &&
    { [ ${#kinds[@]} = 1 ] || launch_second; } || { stop models; exit 1; } ;;
  *) echo "usage: $0 run|start [main] [advisor|none] | stop | unload | load <main> <advisor>" >&2; exit 1 ;;
esac
