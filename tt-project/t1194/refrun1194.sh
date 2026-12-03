#!/bin/bash
# [WAIT_MEM=1] [DRY=1] refrun1194.sh <r1|r3> <out dir name>
# One arm of task 1194's CPU pair (taken up from task 1185's saved state in $D) with the authors' code, fp32 (ref1194.py): base H3, 1344x768, 39 frames (the
# official pipeline's 5 s lower limit lifted, RULE-SIZE-LENGTH.txt), start frame ex4, seed 44. r3 = LightX2V 4 forwards,
# r1 = HyperFlow 8 forwards. Task 1124's refrun.sh, changed for this task:
#   - the run goes through the project's CPU wrapper fasth3-cpu (nice 19, cores 16-23, at most 4 threads);
#   - it starts only with START_GB (200) of host memory available and while fewer than two other fp32 references
#     (processes of the reference venv) run (exit 75 if not; WAIT_MEM=1 waits, up to 8 h);
#   - its environment is emptied (no token of the worker's session reaches code that is not ours; the device mask is
#     kept, so no device is visible) and its HOME is a scratch folder of this task;
#   - it ends itself (exit 75, forwards on disk kept) once the host's available memory falls under FLOOR_GB (40).
# A killed run is started again with the same arguments: the forwards on disk are replayed.
set -u
WHICH=$1; NAME=$2
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/t1194
D=/home/smarton/fasth3/data/t1185; R=/home/smarton/fasth3/data/t1124; A=/home/smarton/models/lightx2v-h3-turbo
PROMPT=$D/inputs/ex4-prompt.txt; IMAGE=$D/inputs/ex4-first.png
case $WHICH in
  r1) W=$A/minimax_h3_hyperflow_8step_v1.0.safetensors ;;
  r3) W=$A/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors ;;
  *) echo "refrun1194: r1 or r3" >&2; exit 2 ;;
esac
[ -f "$PROMPT" ] && [ -f "$IMAGE" ] || { echo "refrun1194: inputs missing under $D/inputs" >&2; exit 2; }
mkdir -p "$D/$NAME" "$D/home" && cd "$D/$NAME" || exit 2
extra=()
[ -z "${DRY:-}" ] || extra+=(--dry)
START_GB=${START_GB:-200}; FLOOR_GB=${FLOOR_GB:-40}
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
if [ -z "${DRY:-}" ]; then
  until [ "$(free_gb)" -ge "$START_GB" ] && [ "$(others)" -lt 2 ]; do
    [ -n "${WAIT_MEM:-}" ] || { echo "refrun1194 $(now): $(free_gb) GB available (needs $START_GB), $(others) other references (needs under 2): not started" >&2; exit 75; }
    [ $n -gt 0 ] || echo "refrun1194 $(now): $(free_gb) GB available, $(others) other references: waiting for $START_GB GB and under 2" >&2
    n=$((n + 1)); [ $n -le 480 ] || { echo "refrun1194 $(now): no room in 8 h: not started" >&2; exit 75; }
    sleep 60
  done
fi
echo "refrun1194 $(now): starting $WHICH with $(free_gb) GB of host memory available, $(others) other references" >&2
# The emptied environment keeps the device mask as this run has it (devices stay hidden: CPU only).
MASK=(TT_VISIBLE_DEVICES="${TT_VISIBLE_DEVICES-}" TTP_NO_DEVICE="${TTP_NO_DEVICE-1}" TTP_DEVICE_MASK="${TTP_DEVICE_MASK-}")
env -i PATH=/usr/bin:/bin HOME="$D/home" LANG=C.UTF-8 TTP_TASK_ID=1194 "${MASK[@]}" \
  "$ROOT/tt-project/harness/bin/fasth3-cpu" "$R/venv-ref/bin/python" -I "$T/ref1194.py" \
  "$WHICH" --out "$D/$NAME" --prompt-file "$PROMPT" --hyperflow-src "$R/src-gh-hyperflow/repo/src" --weights "$W" \
  --image "$IMAGE" --seed 44 --height 768 --width 1344 --num-frames 39 --lift-min-duration --threads 4 "${extra[@]}" &
PID=$!
echo $PID > "$D/$NAME/pid"  # the reference python's own pid (fasth3-cpu execs into it): chain1194.sh reads its peak memory
echo 1000 > /proc/$PID/oom_score_adj 2>/dev/null
trap 'kill -TERM $PID 2>/dev/null' TERM INT
while kill -0 $PID 2>/dev/null; do
  sleep 5
  have=$(free_gb)
  if [ "$have" -lt "$FLOOR_GB" ] && kill -0 $PID 2>/dev/null; then
    echo "refrun1194 $(now): $have GB of host memory available, under $FLOOR_GB GB: this run ends itself, its forwards on disk are kept" >&2
    kill -TERM $PID 2>/dev/null; sleep 10; kill -KILL $PID 2>/dev/null; wait $PID 2>/dev/null
    exit 75
  fi
done
wait $PID
