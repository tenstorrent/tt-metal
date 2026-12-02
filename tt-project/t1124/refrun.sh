#!/bin/bash
# [LX_SHIFT=<video shift>] [REPLAY_ONLY=1] [WAIT_MEM=1] refrun.sh <r1|r3> <out dir name> <cores> <prompt file> [<start frame>|- [<seed>]]
# One CPU reference with the authors' code, fp32 (ref1124.py). A killed run is started again with the same arguments:
# the forwards on disk are replayed. REPLAY_ONLY=1: every forward is on disk and only the decode is left (80 GB).
# Host memory: blx04 has 566 GB and no swap, and a run holds 136 GB. The box-wide out-of-memory kill of 02:32 PST
# 12-02 took two of these runs and a sibling's. So a run starts only while the box keeps HEADROOM_GB free beside it
# (exit 75 if not; WAIT_MEM=1 waits for it, up to 8 h), is the kernel's first pick if memory runs out all the same,
# and ends itself (exit 75, forwards kept) once the box's free memory falls under FLOOR_GB: this run is the one that
# yields, to device jobs, serving and the siblings' references.
set -u
WHICH=$1; NAME=$2; CORES=$3; PROMPT=$4; IMAGE=${5:--}; SEED=${6:-42}
D=/home/smarton/fasth3/data/t1124; A=/home/smarton/models/lightx2v-h3-turbo
case $WHICH in
  r1) W=$A/minimax_h3_hyperflow_8step_v1.0.safetensors ;;
  r3) W=$A/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors ;;
  *) echo "refrun: r1 or r3" >&2; exit 2 ;;
esac
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
mkdir -p "$D/$NAME" && cd "$D/$NAME" || exit 2
extra=()
[ "$IMAGE" = - ] || extra=(--image "$IMAGE")
[ -z "${LX_SHIFT:-}" ] || extra+=(--lx-shift "$LX_SHIFT")
NEED_GB=140
[ -z "${REPLAY_ONLY:-}" ] || { extra+=(--replay-only); NEED_GB=80; }
HEADROOM_GB=${HEADROOM_GB:-100}; FLOOR_GB=${FLOOR_GB:-40}
free_gb() { awk '/^MemAvailable/ { print int($2 / 1048576) }' /proc/meminfo; }
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
n=0
until [ "$(free_gb)" -ge $((NEED_GB + HEADROOM_GB)) ]; do
  [ -n "${WAIT_MEM:-}" ] || { echo "refrun $(now): $(free_gb) GB of host memory free, under $NEED_GB + $HEADROOM_GB GB: not started" >&2; exit 75; }
  [ $n -gt 0 ] || echo "refrun $(now): $(free_gb) GB of host memory free, waiting for $NEED_GB + $HEADROOM_GB GB" >&2
  n=$((n + 1)); [ $n -le 480 ] || { echo "refrun $(now): no room in 8 h: not started" >&2; exit 75; }
  sleep 60
done
echo "refrun $(now): starting with $(free_gb) GB of host memory free" >&2
nice -n 19 taskset -c "$CORES" $D/venv-ref/bin/python -I /home/smarton/fasth3/tt-metal/tt-project/t1124/ref1124.py \
  "$WHICH" --out "$D/$NAME" --prompt-file "$PROMPT" --hyperflow-src $D/src-gh-hyperflow/repo/src --weights "$W" \
  --num-frames 124 --seed "$SEED" --threads 4 "${extra[@]}" &
PID=$!
echo 1000 > /proc/$PID/oom_score_adj 2>/dev/null
trap 'kill -TERM $PID 2>/dev/null' TERM INT
while kill -0 $PID 2>/dev/null; do
  sleep 5
  have=$(free_gb)
  if [ "$have" -lt "$FLOOR_GB" ] && kill -0 $PID 2>/dev/null; then
    echo "refrun $(now): $have GB of host memory free, under $FLOOR_GB GB: this run ends itself, its forwards on disk are kept" >&2
    kill -TERM $PID 2>/dev/null; sleep 10; kill -KILL $PID 2>/dev/null; wait $PID 2>/dev/null
    exit 75
  fi
done
wait $PID
