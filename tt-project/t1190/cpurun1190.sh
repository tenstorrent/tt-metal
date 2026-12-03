#!/bin/bash
# cpurun1190.sh
# Task 1190's one CPU run: forward 1 of the authors' code (r3's setup: LightX2V text clip c4, seed 42, 448x256, 124
# frames, adapter merged our port's way) with the device's rows of blx04 job 274 forced into every block and the
# device's time embedding (job 301's readback) given to every block; beside each fp32 block the same block in bf16
# (fwd1190.py force_passes). Writes /home/smarton/fasth3/data/t1190/cpu-left/left.json and keep/ (op outputs, tables).
# Through fasth3-cpu (one process of this task at a time, 4 threads, nice 19, CPUs 16-23), python -I, the reference
# venv (read only). Starts only with START_GB of host memory available (exit 75 if not: the spec's 220 GB, another
# task of ours runs a 1344x768 fp32 reference) and ends itself (exit 75) once it falls under FLOOR_GB.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1124; R=/home/smarton/fasth3/data/t1161
W=/home/smarton/fasth3/data/t1190; O=$W/cpu-left; PY=$D/venv-ref/bin/python
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
mkdir -p "$O" "$W/keep" "$W/work" && cd "$W/work" || exit 2
[ ! -e "$O/forward00.pt" ] || { echo "cpurun1190: $O/forward00.pt is on disk: nothing to run"; exit 0; }
START_GB=${START_GB:-220}; FLOOR_GB=${FLOOR_GB:-40}
free_gb() { awk '/^MemAvailable/ { print int($2 / 1048576) }' /proc/meminfo; }
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
[ "$(free_gb)" -ge "$START_GB" ] || { echo "cpurun1190 $(now): $(free_gb) GB of host memory available, under $START_GB GB: not started" >&2; exit 75; }
[ -e "$O/text-state.pt" ] || cp $R/cpu-force/text-state.pt "$O/text-state.pt" || exit 3
echo "cpurun1190 $(now): starting with $(free_gb) GB of host memory available" >&2
HF_HUB_OFFLINE=1 $T/harness/bin/fasth3-cpu $PY -I $T/t1190/fwd1190.py r3 --out "$O" --prompt-file $D/c4-prompt.txt \
  --hyperflow-src $D/src-gh-hyperflow/repo/src \
  --weights /home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
  --num-frames 124 --seed 42 --threads 4 --stop-after 1 --merge port \
  --force $R/out/lx.d/lx.d-c4-s42-blk.blocks --force-switch "" \
  --left-temb $R/out/lx.d/lx.d-embedder-t0.pt --left-keep "$W/keep" --left-check 0,24,49 &
PID=$!
echo 1000 > /proc/$PID/oom_score_adj 2>/dev/null
trap 'kill -TERM $PID 2>/dev/null' TERM INT
while kill -0 $PID 2>/dev/null; do
  sleep 5
  have=$(free_gb)
  if [ "$have" -lt "$FLOOR_GB" ] && kill -0 $PID 2>/dev/null; then
    echo "cpurun1190 $(now): $have GB of host memory available, under $FLOOR_GB GB: this run ends itself" >&2
    kill -TERM $PID 2>/dev/null; sleep 10; kill -KILL $PID 2>/dev/null; wait $PID 2>/dev/null
    exit 75
  fi
done
wait $PID; rc=$?
[ -e "$O/left.json" ] && grep -q '"complete": true' "$O/left.json" || { echo "cpurun1190 $(now): left.json is not complete (rc $rc)" >&2; [ $rc -ne 0 ] || rc=4; }
echo "cpurun1190 $(now): ended rc $rc" >&2
exit $rc
