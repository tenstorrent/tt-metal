#!/bin/bash
# ref1296.sh <text|probe|run> <frames> [threads] [more runner options]: one stage of task 1296's CPU reference
# (the authors' code, fp32, ex4 with both pictures as references, 1344x768, seed 44), through harness/bin/fasth3-cpu
# (nice 19, CPUs 16-23). Holds no device. Exit 75: not enough free host memory (nothing is lost; start it again).
# DEADLINE=<epoch>: past it the run is stopped (exit 76); what is on disk stays.
set -u
ROOT=/home/smarton/fasth3/tt-metal
D=$ROOT/tt-project/t1296
V=/home/smarton/fasth3/data/t1124/venv-ref
STAGE=$1; FRAMES=$2; THREADS=${3:-4}; shift; shift; [ $# -gt 0 ] && shift
O=/home/smarton/fasth3/data/t1296/ref/ex4-$FRAMES-s44
PIN=/home/smarton/fasth3/data/t1292/out/pin/pin-fp-d-s44.st-
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
mkdir -p "$O" && cd "$O" || exit 2
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
free_gb() { awk '/^MemAvailable/ { print int($2 / 1048576) }' /proc/meminfo; }
note() { ( cd "$ROOT" && ttp note "$1" ) >> "$O/notes.log" 2>&1 || true; }
case $STAGE in
  text)  [ -e text-state.pt ] && { echo "$(now) text-state.pt is on disk"; exit 0; }; NEED_GB=120 ;;
  probe) grep -q '"done": true' probe.json 2>/dev/null && { echo "$(now) probe.json is on disk"; exit 0; }; NEED_GB=220 ;;
  run)   [ -e DONE ] && { echo "$(now) DONE is on disk: $(head -c 200 DONE)"; exit 0; }; NEED_GB=220 ;;
  *) echo "stage $STAGE?"; exit 2 ;;
esac
HEADROOM_GB=${HEADROOM_GB:-80}; FLOOR_GB=${FLOOR_GB:-40}
F=$(free_gb)
if [ "$F" -lt $((NEED_GB + HEADROOM_GB)) ]; then
  echo "$(now) free host memory $F GB is under $NEED_GB + $HEADROOM_GB GB: not started"; exit 75
fi
DEV=""; [ "$FRAMES" = 158 ] && DEV="$PIN"
echo "$(now) stage $STAGE, $FRAMES frames, $THREADS threads, free $F GB, load $(cut -d' ' -f1-3 /proc/loadavg)"
"$ROOT/tt-project/harness/bin/fasth3-cpu" env GLIBC_TUNABLES=glibc.malloc.hugetlb=1 "$V/bin/python" -I "$D/ref1296.py" \
  --stage "$STAGE" --out "$O" --num-frames "$FRAMES" --threads "$THREADS" --seed 44 --width 1344 --height 768 \
  --prompt-file /home/smarton/fasth3/data/t1124/ex4-prompt.txt \
  --first /home/smarton/fasth3/data/t1275/frames/ex4-first.png --last /home/smarton/fasth3/data/t1275/frames/ex4-last.png \
  --weights /home/smarton/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors \
  --device-prefix "$DEV" "$@" >> "$O/stdout-$STAGE.log" 2>&1 &
PID=$!
echo 1000 > /proc/$PID/oom_score_adj 2>/dev/null
trap 'kill -TERM $PID 2>/dev/null' TERM INT
LAST=$(date +%s)
while kill -0 $PID 2>/dev/null; do
  sleep 5
  T=$(date +%s)
  if [ "$(free_gb)" -lt "$FLOOR_GB" ]; then
    echo "$(now) free host memory under $FLOOR_GB GB: stopping my own process $PID"
    kill -TERM $PID 2>/dev/null; sleep 10; kill -KILL $PID 2>/dev/null; wait $PID 2>/dev/null; exit 75
  fi
  if [ -n "${DEADLINE:-}" ] && [ "$T" -gt "$DEADLINE" ]; then
    echo "$(now) past the deadline of the 36 h cap: stopping my own process $PID"
    kill -TERM $PID 2>/dev/null; sleep 10; kill -KILL $PID 2>/dev/null; wait $PID 2>/dev/null; exit 76
  fi
  if [ "$STAGE" = run ] && [ $((T - LAST)) -ge 6000 ]; then
    LAST=$T
    note "progress: task #1296 CPU reference at $(now): $(head -c 300 status.txt 2>/dev/null || echo 'loading')"
  fi
done
wait $PID; rc=$?
echo "$(now) stage $STAGE ended, exit $rc"
[ $rc -ne 0 ] && tail -n 20 "$O/stdout-$STAGE.log"
exit $rc
