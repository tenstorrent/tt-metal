#!/bin/bash
# cpurun1196.sh '<name=DIR[:blocks];name=DIR[:blocks]...>'
# Task 1196's CPU read: task 1190's reader (fwd1196.py, a copy of fwd1190.py) on each arm's rows of forward 1 of the
# LightX2V text clip (c4, seed 42, 448x256, 124 frames, adapter merged our port's way), the device's time embedding
# (job 301's readback) given to every block, beside each fp32 block the same block in bf16. One process and one model
# load for all arms; an arm whose left-<name>.json is complete is skipped, so a rerun goes on where a stop left it.
# Writes /home/smarton/fasth3/data/t1196/cpu-left/left-<name>.json.
# Through fasth3-cpu (one process of this task at a time, 4 threads, nice 19, CPUs 16-23), python -I, the reference
# venv (read only). Starts only with START_GB of host memory available (exit 75 if not; other fp32 references run on
# this host) and ends itself (exit 75) once it falls under FLOOR_GB. From tt-project/t1190/cpurun1190.sh.
set -u
FORCE=${1:?the arms: 'name=DIR[:blocks];...'}
T=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1124; R=/home/smarton/fasth3/data/t1161
W=/home/smarton/fasth3/data/t1196; O=$W/cpu-left; PY=$D/venv-ref/bin/python
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
mkdir -p "$O" "$W/work" && cd "$W/work" || exit 2
START_GB=${START_GB:-220}; FLOOR_GB=${FLOOR_GB:-40}
free_gb() { awk '/^MemAvailable/ { print int($2 / 1048576) }' /proc/meminfo; }
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
[ "$(free_gb)" -ge "$START_GB" ] || { echo "cpurun1196 $(now): $(free_gb) GB of host memory available, under $START_GB GB: not started" >&2; exit 75; }
[ -e "$O/text-state.pt" ] || cp $R/cpu-force/text-state.pt "$O/text-state.pt" || exit 3
rm -f "$O/stopped"
echo "cpurun1196 $(now): starting with $(free_gb) GB of host memory available: $FORCE" >&2
HF_HUB_OFFLINE=1 $T/harness/bin/fasth3-cpu $PY -I $T/t1196/fwd1196.py r3 --out "$O" --prompt-file $D/c4-prompt.txt \
  --hyperflow-src $D/src-gh-hyperflow/repo/src \
  --weights /home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
  --num-frames 124 --seed 42 --threads 4 --stop-after 1 --merge port \
  --force "$FORCE" --force-switch "" --left-temb $R/out/lx.d/lx.d-embedder-t0.pt --left-check "" &
PID=$!
echo 1000 > /proc/$PID/oom_score_adj 2>/dev/null
trap 'kill -TERM $PID 2>/dev/null' TERM INT
while kill -0 $PID 2>/dev/null; do
  sleep 5
  have=$(free_gb)
  if [ "$have" -lt "$FLOOR_GB" ] && kill -0 $PID 2>/dev/null; then
    echo "cpurun1196 $(now): $have GB of host memory available, under $FLOOR_GB GB: this run ends itself" >&2
    kill -TERM $PID 2>/dev/null; sleep 10; kill -KILL $PID 2>/dev/null; wait $PID 2>/dev/null
    exit 75
  fi
done
wait $PID; rc=$?
[ "$(cat "$O/stopped" 2>/dev/null)" = arms ] || { echo "cpurun1196 $(now): the arms were not all read (rc $rc)" >&2; [ $rc -ne 0 ] || rc=4; }
echo "cpurun1196 $(now): ended rc $rc: $(ls "$O"/left-*.json 2>/dev/null | tr '\n' ' ')" >&2
exit $rc
