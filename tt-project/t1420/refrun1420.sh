#!/bin/bash
# [WAIT_MEM=1] refrun1420.sh <seed>
# Task 1420's CPU reference of HyperFlow (8 forwards) with the authors' code, fp32 (ref1420.py): base H3, hedgehog
# start picture ex4, 1344x768, 107 frames (the frame count serving uses for 4 s; the official pipeline's 5 s lower
# limit lifted), start noise from the ltx-rt tree's own call for the seed (noise1420.py, $D/noise-s<seed>).
# After task 1194's refrun1194.sh:
#   - the run goes through the project's CPU wrapper fasth3-cpu (nice 19), REF_THREADS threads (12, the most the
#     task's order allows) on the CPUs REF_CPUS (48-63: not the wrapper's 16-23, which another task's render and
#     every task's batches share; at 23:21 PST 12-06 this render got 2.0 of its 8 cores there);
#   - it starts only with START_GB (220) of host memory available and while fewer than two other fp32 references
#     (processes of the reference venv) run (exit 75 if not; WAIT_MEM=1 waits, up to 8 h);
#   - its environment is emptied (no token of the worker's session reaches code that is not ours; the device mask is
#     kept, so no device is visible) and its HOME is a scratch folder of this task;
#   - it ends itself (exit 75, forwards on disk kept) once the host's available memory falls under FLOOR_GB (60).
# A killed run is started again with the same arguments: the forwards on disk are replayed.
set -u
SEED=$1
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/t1420
D=/home/smarton/fasth3/data/t1420; R=/home/smarton/fasth3/data/t1124
W=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors
PROMPT=/home/smarton/fasth3/data/t1185/inputs/ex4-prompt.txt; IMAGE=/home/smarton/fasth3/data/t1185/inputs/ex4-first.png
NAME=ref-s$SEED; NOISE=$D/noise-s$SEED
[ -f "$PROMPT" ] && [ -f "$IMAGE" ] && [ -f "$W" ] || { echo "refrun1420: prompt, picture or weights missing" >&2; exit 2; }
[ -f "$NOISE/noise.json" ] || { echo "refrun1420: no start noise in $NOISE (noise1420.py makes it)" >&2; exit 2; }
mkdir -p "$D/$NAME" "$D/home" && cd "$D/$NAME" || exit 2
START_GB=${START_GB:-220}; FLOOR_GB=${FLOOR_GB:-60}
THREADS=${REF_THREADS:-12}; CPUS=${REF_CPUS:-48-63}
free_gb() { awk '/^MemAvailable/ { print int($2 / 1048576) }' /proc/meminfo; }
others() {  # other fp32 references: processes of the reference venv's python, any task's
  local n=0 c
  for c in /proc/[0-9]*/cmdline; do
    if { tr '\0' ' ' < "$c"; } 2>/dev/null | grep -q 'venv-ref/bin/python'; then n=$((n + 1)); fi
  done
  echo $n
}
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
n=0
until [ "$(free_gb)" -ge "$START_GB" ] && [ "$(others)" -lt 2 ]; do
  [ -n "${WAIT_MEM:-}" ] || { echo "refrun1420 $(now): $(free_gb) GB available (needs $START_GB), $(others) other references (needs under 2): not started" >&2; exit 75; }
  [ $n -gt 0 ] || echo "refrun1420 $(now): $(free_gb) GB available, $(others) other references: waiting for $START_GB GB and under 2" >&2
  n=$((n + 1)); [ $n -le 480 ] || { echo "refrun1420 $(now): no room in 8 h: not started" >&2; exit 75; }
  sleep 60
done
echo "refrun1420 $(now): starting seed $SEED with $(free_gb) GB of host memory available, $(others) other references; $THREADS threads on CPUs $CPUS" >&2
# The emptied environment keeps the device mask as this run has it (devices stay hidden: CPU only).
MASK=(TT_VISIBLE_DEVICES="${TT_VISIBLE_DEVICES-}" TTP_NO_DEVICE="${TTP_NO_DEVICE-1}" TTP_DEVICE_MASK="${TTP_DEVICE_MASK-}")
env -i PATH=/usr/bin:/bin HOME="$D/home" LANG=C.UTF-8 TTP_TASK_ID=1420 FASTH3_CPU_THREAD_CAP="$THREADS" \
  FASTH3_CPU_LIST="$CPUS" "${MASK[@]}" \
  "$ROOT/tt-project/harness/bin/fasth3-cpu" "$R/venv-ref/bin/python" -I "$T/ref1420.py" \
  r1 --out "$D/$NAME" --prompt-file "$PROMPT" --hyperflow-src "$R/src-gh-hyperflow/repo/src" --weights "$W" \
  --image "$IMAGE" --seed "$SEED" --height 768 --width 1344 --num-frames 107 --lift-min-duration \
  --threads "$THREADS" \
  --noise-dir "$NOISE" &
PID=$!
echo $PID > "$D/$NAME/pid"  # the reference python's own pid (fasth3-cpu execs into it)
echo 1000 > /proc/$PID/oom_score_adj 2>/dev/null
trap 'kill -TERM $PID 2>/dev/null' TERM INT
while kill -0 $PID 2>/dev/null; do
  sleep 5
  have=$(free_gb)
  if [ "$have" -lt "$FLOOR_GB" ] && kill -0 $PID 2>/dev/null; then
    echo "refrun1420 $(now): $have GB of host memory available, under $FLOOR_GB GB: this run ends itself, its forwards on disk are kept" >&2
    kill -TERM $PID 2>/dev/null; sleep 10; kill -KILL $PID 2>/dev/null; wait $PID 2>/dev/null
    exit 75
  fi
done
wait $PID
