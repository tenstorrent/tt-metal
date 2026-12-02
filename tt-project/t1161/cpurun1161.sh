#!/bin/bash
# cpurun1161.sh <auth-bf16|own|t-bf16|merged|enc-bf16|force> [<device .emb.pt>]
# One forward 1 of the authors' code on CPU (r3's setup: LightX2V text clip c4, seed 42, 448x256, 124 frames),
# written to /home/smarton/fasth3/data/t1161/cpu-<arm>/forward00.pt, with one thing changed against r3:
#   auth-bf16, own  the prompt embeddings (mkstate1161.py), fp32 arithmetic
#   t-bf16          the transformer in bfloat16 as the authors' examples load it (fwd1161.py --transformer-dtype bf16)
#   merged          the adapter merged into bf16 weights our port's way, fp32 arithmetic (fwd1161.py --merge port)
#   force           the authors' fp32 blocks on the device's block inputs of the blk arm (fwd1161.py --force): each
#                   block's own difference, and forward 1 with the device's rows handed over at blocks 0, 12, 24, 36, 48, 50
#   enc-bf16        the text encoder in bfloat16, the dtype of its released files (fwd1161.py --encoder-dtype bf16);
#                   the transformer in fp32
# Through fasth3-cpu (one process of this task at a time, 4 threads, nice 19, CPUs 16-23). Host memory as t1124's
# refrun.sh: a run holds 136 GB, starts only with 140 + HEADROOM_GB free (exit 75 if not), and ends itself (exit 75)
# once the box's free memory falls under FLOOR_GB.
set -u
ARM=$1; DUMP=${2:-}
T=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1124; R=/home/smarton/fasth3/data/t1161
O=$R/cpu-$ARM; PY=$D/venv-ref/bin/python
case $ARM in
  auth-bf16|own) EXTRA=; STATE_ARM=$ARM ;;
  t-bf16) EXTRA="--transformer-dtype bf16"; STATE_ARM=auth ;;
  merged) EXTRA="--merge port --block-rows 4"; STATE_ARM=auth ;;
  enc-bf16) EXTRA="--encoder-dtype bf16"; STATE_ARM= ;;
  force) EXTRA="--merge port --force $R/out/lx.d/lx.d-c4-s42-blk.blocks --force-ref-rows $R/cpu-merged/blocks00.pt"; STATE_ARM=auth ;;
  *) echo "cpurun1161: arm $ARM" >&2; exit 2 ;;
esac
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
mkdir -p "$O" "$R/work" && cd "$R/work" || exit 2
[ ! -e "$O/forward00.pt" ] || { echo "cpurun1161: $O/forward00.pt is on disk: nothing to run"; exit 0; }
HEADROOM_GB=${HEADROOM_GB:-100}; FLOOR_GB=${FLOOR_GB:-40}
free_gb() { awk '/^MemAvailable/ { print int($2 / 1048576) }' /proc/meminfo; }
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
[ "$(free_gb)" -ge $((140 + HEADROOM_GB)) ] || { echo "cpurun1161 $(now): $(free_gb) GB of host memory free, under 140 + $HEADROOM_GB GB: not started" >&2; exit 75; }
[ -z "$STATE_ARM" ] || [ -e "$O/text-state.pt" ] || HF_HUB_OFFLINE=1 $PY -I $T/t1161/mkstate1161.py "$STATE_ARM" $D/ref-r3/text-state.pt "$O/text-state.pt" $DUMP || exit 3
echo "cpurun1161 $(now): $ARM starting with $(free_gb) GB of host memory free" >&2
$T/harness/bin/fasth3-cpu $PY -I $T/t1161/fwd1161.py r3 --out "$O" --prompt-file $D/c4-prompt.txt \
  --hyperflow-src $D/src-gh-hyperflow/repo/src \
  --weights /home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
  --num-frames 124 --seed 42 --threads 4 --stop-after 1 $EXTRA &
PID=$!
echo 1000 > /proc/$PID/oom_score_adj 2>/dev/null
trap 'kill -TERM $PID 2>/dev/null' TERM INT
while kill -0 $PID 2>/dev/null; do
  sleep 5
  have=$(free_gb)
  if [ "$have" -lt "$FLOOR_GB" ] && kill -0 $PID 2>/dev/null; then
    echo "cpurun1161 $(now): $have GB of host memory free, under $FLOOR_GB GB: this run ends itself" >&2
    kill -TERM $PID 2>/dev/null; sleep 10; kill -KILL $PID 2>/dev/null; wait $PID 2>/dev/null
    exit 75
  fi
done
wait $PID; rc=$?
[ -e "$O/forward00.pt" ] || { echo "cpurun1161 $(now): no forward00.pt (rc $rc)" >&2; [ $rc -ne 0 ] || rc=4; }
exit $rc
