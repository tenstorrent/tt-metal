#!/bin/bash
# [WAIT_MEM=1] [DRY=1] refrun1200.sh [out dir name, default ex4-s44-f22]
# Task #1200's CPU reference with the authors' code, fp32 (ref1200.py): Sulphur 3's folder copy + HyperFlow at
# 8 forwards, 448x256, 22 frames (the official pipeline's 5 s lower limit lifted), start frame ex4, seed 44.
# Each forward's input, output and time values are saved as .npy beside the .pt files. From tt-project/t1194/refrun1194.sh:
#   - the run goes through the project's CPU wrapper fasth3-cpu (nice 19, cores 16-23, at most 4 threads);
#   - it starts only with START_GB (216: the sized peak of 115.5 GB plus 100) of host memory available and while no
#     other fp32 reference (a process of the reference venv) whose command line matches BLOCK_PAT runs (exit 75 if
#     not; WAIT_MEM=1 waits, up to 8 h). BLOCK_PAT's default is every task's; BLOCK_PAT=/t1188/ is the spec's own
#     gate ("not while task 1188's CPU reference still runs"), used from 05:50 PST 12-03 on: the default kept this
#     small run behind task 1185's 1344x768 reference for hours;
#   - its environment is emptied (no token of the worker's session reaches code that is not ours; the device mask is
#     kept, so no device is visible) and its HOME is a scratch folder of this task;
#   - it ends itself (exit 75, forwards on disk kept) once the host's available memory falls under FLOOR_GB (60):
#     the first CPU job to yield.
# A killed run is started again with the same arguments: the forwards on disk are replayed.
set -u
NAME=${1:-ex4-s44-f22}
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/t1200
D=/home/smarton/fasth3/data/t1200/ref; R=/home/smarton/fasth3/data/t1124
M=/home/smarton/models/sulphur-3/h3-layout; W=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors
PROMPT=$R/ex4-prompt.txt; IMAGE=$R/ex4-first-448x256.png
for f in "$PROMPT" "$IMAGE" "$W" "$M/model_index.json" "$M/transformer" "$R/venv-ref/bin/python" "$R/src-gh-hyperflow/repo/src" "$T/ref1200.py"; do
  [ -e "$f" ] || { echo "refrun1200: missing $f" >&2; exit 2; }
done
mkdir -p "$D/$NAME" "$D/home" && cd "$D/$NAME" || exit 2
extra=()
[ -z "${DRY:-}" ] || extra+=(--dry)
START_GB=${START_GB:-216}; FLOOR_GB=${FLOOR_GB:-60}
free_gb() { awk '/^MemAvailable/ { print int($2 / 1048576) }' /proc/meminfo; }
BLOCK_PAT=${BLOCK_PAT:-venv-ref/bin/python}
others() {  # other fp32 references that hold this one back: processes of the reference venv's python matching BLOCK_PAT
  local n=0 c l
  for c in /proc/[0-9]*/cmdline; do
    l=$({ tr '\0' ' ' < "$c"; } 2>/dev/null) || continue
    case "$l" in *venv-ref/bin/python*) ;; *) continue ;; esac
    if printf '%s' "$l" | grep -q -- "$BLOCK_PAT"; then n=$((n + 1)); fi
  done
  echo $n
}
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
n=0
if [ -z "${DRY:-}" ]; then
  until [ "$(free_gb)" -ge "$START_GB" ] && [ "$(others)" -lt 1 ]; do
    [ -n "${WAIT_MEM:-}" ] || { echo "refrun1200 $(now): $(free_gb) GB available (needs $START_GB), $(others) references matching $BLOCK_PAT (needs none): not started" >&2; exit 75; }
    [ $n -gt 0 ] || echo "refrun1200 $(now): $(free_gb) GB available, $(others) references matching $BLOCK_PAT: waiting for $START_GB GB and none" >&2
    n=$((n + 1)); [ $n -le 480 ] || { echo "refrun1200 $(now): no room in 8 h: not started" >&2; exit 75; }
    sleep 60
  done
fi
echo "refrun1200 $(now): starting with $(free_gb) GB of host memory available, $(others) references matching $BLOCK_PAT" >&2
# The emptied environment keeps the device mask as this run has it (devices stay hidden: CPU only).
MASK=(TT_VISIBLE_DEVICES="${TT_VISIBLE_DEVICES-}" TTP_NO_DEVICE="${TTP_NO_DEVICE-1}" TTP_DEVICE_MASK="${TTP_DEVICE_MASK-}")
env -i PATH=/usr/bin:/bin HOME="$D/home" LANG=C.UTF-8 TTP_TASK_ID=1200 "${MASK[@]}" \
  "$ROOT/tt-project/harness/bin/fasth3-cpu" "$R/venv-ref/bin/python" -I "$T/ref1200.py" \
  r1 --out "$D/$NAME" --prompt-file "$PROMPT" --hyperflow-src "$R/src-gh-hyperflow/repo/src" --model "$M" --weights "$W" \
  --image "$IMAGE" --seed 44 --height 256 --width 448 --num-frames 22 --lift-min-duration --threads 4 "${extra[@]}" &
PID=$!
echo $PID > "$D/$NAME/pid"  # the reference python's own pid (fasth3-cpu execs into it)
echo 1000 > /proc/$PID/oom_score_adj 2>/dev/null
trap 'kill -TERM $PID 2>/dev/null' TERM INT
while kill -0 $PID 2>/dev/null; do
  sleep 5
  have=$(free_gb)
  if [ "$have" -lt "$FLOOR_GB" ] && kill -0 $PID 2>/dev/null; then
    echo "refrun1200 $(now): $have GB of host memory available, under $FLOOR_GB GB: this run ends itself, its forwards on disk are kept" >&2
    kill -TERM $PID 2>/dev/null; sleep 10; kill -KILL $PID 2>/dev/null; wait $PID 2>/dev/null
    exit 75
  fi
done
wait $PID
