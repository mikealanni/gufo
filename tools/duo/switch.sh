#!/usr/bin/env bash
# switch.sh duo <main> | solo <model> [context in k]: moves port 8900 between the jev guard (one model) and the duo pair.
set -u
HERE=$(dirname "$(readlink -f "$0")")
MODE=${1:-}; MODEL=${2:-}; CTX_K=${3:-0}
STATE=$HERE/run/switch.state
WAIT_S=600
LAUNCHER=${DUO_LAUNCHER:-$HOME/run-gufo.sh}
STOP_GUARD=${DUO_STOP_GUARD:-$HOME/jev-stop.sh}   # stops the guard and its model
RUN_DRY=${DUO_DRY:-}
advisor() { python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["duo"].get(sys.argv[2], ""))' "$HERE/duo.json" "$1"; }
do_() { if [ -n "$RUN_DRY" ]; then echo "would run: $*"; else "$@"; fi; }

case "$MODE" in
  duo) ADVISOR=$(advisor "$MODEL"); [ -n "$ADVISOR" ] || { echo "no duo pair for '$MODEL' in duo.json" >&2; exit 2; } ;;
  solo) [[ "$MODEL" =~ ^[a-z0-9.-]+$ && "$CTX_K" =~ ^[0-9]+$ ]] || { echo "bad model name or context" >&2; exit 2; } ;;
  *) echo "usage: $0 duo <main> | solo <model>" >&2; exit 2 ;;
esac

mkdir -p "$HERE/run"
[ -n "$RUN_DRY" ] || exec >>"$HERE/run/switch.log" 2>&1
exec 9>"$HERE/run/switch.lock"
flock -n 9 || { echo "a switch is already in progress"; exit 0; }
echo "$(date '+%F %T') switch $MODE $MODEL $CTX_K"
unset CTX JOBS PORT HOST GUFO_MODEL GUFO_LOG GUFO_BIN
LABEL=$MODEL; [ "$MODE" = duo ] && LABEL=$MODEL-duo
state() { [ -n "$RUN_DRY" ] || echo "$*" >"$STATE"; }
fail() { state "failed $LABEL: $* (see $HERE/run/switch.log)"; echo "failed: $*"; exit 1; }
busy() {
  (exec 3<>/dev/tcp/127.0.0.1/8900) 2>/dev/null || (exec 3<>/dev/tcp/127.0.0.1/8901) 2>/dev/null ||
    pgrep -x gufo >/dev/null || pgrep -x gufo-gen >/dev/null || pgrep -x gufo-judge >/dev/null
}
state "loading $LABEL $$"
do_ sleep 2
do_ "$HERE/duo.sh" stop
if [ -n "$RUN_DRY" ] || busy; then
  do_ "$STOP_GUARD" || fail "the old model did not stop"
fi
if [ "$MODE" = duo ]; then
  do_ "$HERE/duo.sh" start "$MODEL" "$ADVISOR" 9>&- || fail "duo did not start"
  [ -n "$RUN_DRY" ] || rm -f "$STATE"
  exit 0
fi
envs=("GUFO_MODEL=$MODEL")
[ "$CTX_K" -gt 0 ] && envs+=("CTX=$((CTX_K * 1024))")
if [ -n "$RUN_DRY" ]; then echo "would run: ${envs[*]} $LAUNCHER"; exit 0; fi
if ! env "${envs[@]}" GUFO_GUARD=0 PRECHECK=1 "$LAUNCHER"; then
  envs+=(JOBS=1)
  env "${envs[@]}" GUFO_GUARD=0 PRECHECK=1 "$LAUNCHER" || fail "$MODEL does not fit, even with 1 job"
fi
env "${envs[@]}" setsid "$LAUNCHER" </dev/null >"$HERE/run/solo.out" 2>&1 9>&- &
pid=$!
for _ in $(seq "$WAIT_S"); do
  if curl -sf -m2 http://127.0.0.1:8900/jev-guard/status >/dev/null; then rm -f "$STATE"; exit 0; fi
  kill -0 "$pid" 2>/dev/null || break
  sleep 1
done
fail "the guard did not come up, see $HERE/run/solo.out"
