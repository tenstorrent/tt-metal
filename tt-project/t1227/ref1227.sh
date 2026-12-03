#!/bin/bash
# [WAIT_MEM=1] [REPLAY_ONLY=1] ref1227.sh <anchored|plain> [<seed>]
# One CPU reference for task 1227 (ref1227.py: the official pipeline's ref2va workflow with the LightX2V ref2v
# adapter, ex4's first and last picture at 448x256, 124 frames). Start it through tt-project/harness/bin/fasth3-cpu
# (CPUs 16-23, 4 threads, nice 19, one at a time per task). A killed run is started again with the same arguments:
# the conditioning and the forwards on disk are read back.
# Host memory guard as tt-project/t1124/refrun.sh: starts only while the box keeps HEADROOM_GB free beside the run
# (exit 75 if not; WAIT_MEM=1 waits up to 8 h), is the kernel's first pick if memory runs out, and ends itself
# (exit 75, forwards kept) once free memory falls under FLOOR_GB.
set -u
WHICH=${1:?anchored or plain}; SEED=${2:-44}
D=/home/smarton/fasth3/data/t1227/ref; V=/home/smarton/fasth3/data/t1124/venv-ref
W=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
O=$D/ex4-$WHICH-s$SEED
mkdir -p "$O" && cd "$O" || exit 2
[ ! -e DONE ] || { echo "ref1227: $O is done"; bash /home/smarton/fasth3/tt-metal/tt-project/t1227/postref1227.sh "$WHICH"; exit 0; }
extra=()
NEED_GB=140
[ -z "${REPLAY_ONLY:-}" ] || { extra+=(--replay-only); NEED_GB=80; }
HEADROOM_GB=${HEADROOM_GB:-100}; FLOOR_GB=${FLOOR_GB:-40}
free_gb() { awk '/^MemAvailable/ { print int($2 / 1048576) }' /proc/meminfo; }
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
n=0
until [ "$(free_gb)" -ge $((NEED_GB + HEADROOM_GB)) ]; do
  [ -n "${WAIT_MEM:-}" ] || { echo "ref1227 $(now): $(free_gb) GB of host memory free, under $NEED_GB + $HEADROOM_GB GB: not started" >&2; exit 75; }
  [ $n -gt 0 ] || echo "ref1227 $(now): $(free_gb) GB of host memory free, waiting for $NEED_GB + $HEADROOM_GB GB" >&2
  n=$((n + 1)); [ $n -le 480 ] || { echo "ref1227 $(now): no room in 8 h: not started" >&2; exit 75; }
  sleep 60
done
echo "ref1227 $(now): starting $WHICH with $(free_gb) GB of host memory free" >&2
$V/bin/python -I /home/smarton/fasth3/tt-metal/tt-project/t1227/ref1227.py "$WHICH" --out "$O" \
  --prompt-file /home/smarton/fasth3/data/t1124/ex4-prompt.txt --weights "$W" --num-frames 124 --seed "$SEED" \
  --first $D/ex4-first-448x256.png --last $D/ex4-last-448x256.png --threads 4 "${extra[@]}" &
PID=$!
echo 1000 > /proc/$PID/oom_score_adj 2>/dev/null
trap 'kill -TERM $PID 2>/dev/null' TERM INT
while kill -0 $PID 2>/dev/null; do
  sleep 5
  have=$(free_gb)
  if [ "$have" -lt "$FLOOR_GB" ] && kill -0 $PID 2>/dev/null; then
    echo "ref1227 $(now): $have GB of host memory free, under $FLOOR_GB GB: this run ends itself, its forwards on disk are kept" >&2
    kill -TERM $PID 2>/dev/null; sleep 10; kill -KILL $PID 2>/dev/null; wait $PID 2>/dev/null
    exit 75
  fi
done
wait $PID
rc=$?
# measured and shown inside this same fasth3-cpu place (seconds): meas/ref-<arm>.jsonl, stills, clip and the page
[ $rc != 0 ] || bash /home/smarton/fasth3/tt-metal/tt-project/t1227/postref1227.sh "$WHICH" || echo "ref1227 $(now): the measuring step failed (the run itself is kept)" >&2
exit $rc
