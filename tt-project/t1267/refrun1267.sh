#!/bin/bash
# refrun1267.sh <name> <width> <height> <frames> [lift]: one CPU reference of task 1267, the first+last-frame
# LightX2V job (base H3 + LightX2V fl2v v1.3, 4 forwards, seed 44) with the authors' own code, fp32, through
# fasth3-cpu (4 threads, nice 19, CPUs 16-23). From tt-project/t1194/refrun1194.sh; new here: the last picture,
# the size and frame count as arguments. `lift` lifts the authors' 5 s minimum (the 39-frame run needs it).
# NOISE_ONLY=1 stops before forward 1 with the text state and the start noise on disk (for the device twin).
# Waits for START_GB of host memory with WAIT_MEM=1 (else exit 75); ends itself under FLOOR_GB.
set -u
NAME=${1:?name}; WIDTH=${2:?width}; HEIGHT=${3:?height}; FRAMES=${4:?frames}; LIFT=${5:-}
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/t1267
D=/home/smarton/fasth3/data/t1267; R=/home/smarton/fasth3/data/t1124; A=/home/smarton/models/lightx2v-h3-turbo
PROMPT=$D/inputs/ex4-prompt.txt; FIRST=$D/inputs/first.jpg; LAST=$D/inputs/last.jpg
W=$A/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
for f in "$PROMPT" "$FIRST" "$LAST" "$W"; do
  [ -f "$f" ] || { echo "refrun1267: no $f" >&2; exit 2; }
done
mkdir -p "$D/$NAME" "$D/home" && cd "$D/$NAME" || exit 2
extra=(); [ -z "${DRY:-}" ] || extra+=(--dry)
[ "$LIFT" != lift ] || extra+=(--lift-min-duration)
[ -z "${NOISE_ONLY:-}" ] || extra+=(--noise-only)  # text state and start noise only: stops before forward 1
START_GB=${START_GB:-150}; FLOOR_GB=${FLOOR_GB:-40}
free_gb() { awk '/^MemAvailable/ { print int($2 / 1048576) }' /proc/meminfo; }
others() {  # other references with the authors' code running on this host: processes whose own program is the
  # reference venv's python (a wrapper shell that only names it in an argument is not one: on 12-03 15:19 PST one
  # script of another task counted as 2 through its `sh -c` wrapper, and this run waited with 460 GB free)
  local n=0 f a0
  for f in /proc/[0-9]*/cmdline; do
    a0=; IFS= read -r -d '' a0 < "$f" || true
    case $a0 in */venv-ref/bin/python*) n=$((n + 1)) ;; esac
  done 2>/dev/null
  echo $n
}
if [ -z "${DRY:-}" ]; then
  n=0
  until [ "$(free_gb)" -ge "$START_GB" ] && [ "$(others)" -lt 2 ]; do
    [ -n "${WAIT_MEM:-}" ] || { echo "refrun1267 $NAME: $(free_gb) GB available, $(others) other references: no room"; exit 75; }
    n=$((n + 1)); [ $n -le 480 ] || { echo "refrun1267 $NAME: no room in 8 hours"; exit 75; }
    sleep 60
  done
fi
echo "refrun1267 $NAME ${WIDTH}x$HEIGHT x $FRAMES frames starting $(TZ=America/Los_Angeles date '+%m-%d %H:%M PST'), $(free_gb) GB of host memory available"
MASK=(TT_VISIBLE_DEVICES="${TT_VISIBLE_DEVICES-}" TTP_NO_DEVICE="${TTP_NO_DEVICE-1}" TTP_DEVICE_MASK="${TTP_DEVICE_MASK-}")
env -i PATH=/usr/bin:/bin HOME="$D/home" LANG=C.UTF-8 TTP_TASK_ID=1267 "${MASK[@]}" \
  "$ROOT/tt-project/harness/bin/fasth3-cpu" "$R/venv-ref/bin/python" -I "$T/ref1267.py" \
  r3 --out "$D/$NAME" --prompt-file "$PROMPT" --hyperflow-src "$R/src-gh-hyperflow/repo/src" --weights "$W" \
  --image "$FIRST" --last-image "$LAST" --seed 44 --height "$HEIGHT" --width "$WIDTH" --num-frames "$FRAMES" \
  --threads 4 "${extra[@]}" &
PID=$!
echo $PID > "$D/$NAME/pid"
echo 1000 > /proc/$PID/oom_score_adj 2>/dev/null
trap 'kill -TERM $PID 2>/dev/null' TERM INT
while kill -0 $PID 2>/dev/null; do
  sleep 5
  have=$(free_gb)
  if [ "$have" -lt "$FLOOR_GB" ]; then
    echo "refrun1267 $NAME: $have GB of host memory available, under the $FLOOR_GB GB floor: this run ends itself"
    kill -TERM $PID 2>/dev/null; sleep 10; kill -KILL $PID 2>/dev/null; wait $PID 2>/dev/null; exit 75
  fi
done
wait $PID
