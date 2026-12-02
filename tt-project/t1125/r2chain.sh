#!/bin/bash
# r2chain.sh [<pid of a reference process to wait for>]
# Task #1125's CPU references, one big process at a time under the host memory rule of 02:55 PST 12-02:
#   a stage starts only with 120 GB of MemAvailable; after each forward MemAvailable is read, and under 60 GB the
#   process is stopped (kept forwards are replayed on the next start) until 120 GB is available again;
#   under 25 GB at any time it is stopped at once (the base-model references go first).
# Stages: loader compare of v1n.safetensors, R2 of ex4 seed 44, R2 of text case c4 seed 42. Each resumes; a finished one is skipped.
# Safe to rerun from the start. exit 0 all three kept, 1 a stage failed twice.
set -u
D=/home/smarton/fasth3/data/t1125; T=/home/smarton/fasth3/tt-metal/tt-project/t1125
WT=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1125
PY="env -i HOME=$D/venv-home PATH=/usr/bin:/bin OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 19 taskset -c 28-31 $D/comfy-venv/bin/python -I"
M=$D/comfy-models
REFARGS="--comfy $D/comfyui --unet /home/sulphur/models/v1/v1t.safetensors --te $M/qwen3vl_32b_minimax_h3_bf16.safetensors --vae $M/minimax_h3_video_vae_fp16.safetensors --audio-vae $M/minimax_h3_audio_vae_fp32.safetensors --width 448 --height 256 --threads 4"
avail() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
log() { echo "[$(TZ=America/Los_Angeles date '+%H:%M:%S PST')] $*" | tee -a $D/ref/chain.log; }
gate() { local told=0; while [ "$(avail)" -lt "$1" ]; do [ $told = 1 ] || log "waits: MemAvailable $(avail) GB, under $1"; told=1; sleep 60; done; }
stage() {  # stage <name> <out dir> <done file> <command...>
  local name=$1 out=$2 done=$3; shift 3
  local tries=0 pid last n m stopped rc
  mkdir -p $out
  while [ ! -e $out/$done ]; do
    gate 120
    log "$name: starts, MemAvailable $(avail) GB"
    (cd $D/tmp && exec "$@") & pid=$!
    last=$(ls $out/fwd-*.json 2>/dev/null | wc -l); stopped=0
    while kill -0 $pid 2>/dev/null; do
      sleep 20; m=$(avail); n=$(ls $out/fwd-*.json 2>/dev/null | wc -l)
      if [ "$m" -lt 25 ]; then log "$name: MemAvailable $m GB, under 25: stopped at once"; stopped=1
      elif [ "$n" -gt "$last" ]; then
        last=$n; log "$name: forward $n kept, MemAvailable $m GB"
        [ "$m" -ge 60 ] || { log "$name: under 60 GB after forward $n: stopped until 120 GB is available"; stopped=1; }
      fi
      [ $stopped = 0 ] || { kill -TERM $pid 2>/dev/null; break; }
    done
    wait $pid; rc=$?
    [ ! -e $out/$done ] || break
    [ $stopped = 1 ] && continue
    tries=$((tries + 1)); log "$name: ended rc $rc without $done (try $tries)"
    [ $tries -lt 2 ] || return 1
  done
  log "$name: kept ($out/$done)"
}
OLD=${1:-}
if [ -n "$OLD" ]; then
  while kill -0 "$OLD" 2>/dev/null && grep -qa ref1125 /proc/$OLD/cmdline 2>/dev/null; do sleep 10; done
  log "the earlier reference process $OLD has ended"
fi
stage loadercmp-v1n $D/loadercmp-v1n loader-compare.json $PY $T/loadercmp1125.py --comfy $D/comfyui --unet /home/sulphur/models/v1/v1n.safetensors \
  --converter $WT/models/tt_dit/models/transformers/minimax_h3/convert_comfy_minimax_h3.py --out $D/loadercmp-v1n --dtype bf16 --threads 4 || exit 1
stage r2-ex4 $D/ref/ex4-s44 done.json $PY $T/ref1125.py $REFARGS --out $D/ref/ex4-s44 --prompt-file /home/smarton/fasth3/data/t1124/ex4-prompt.txt \
  --image $D/frames/ex4-first-448x256.png --seed 44 --frames 124 || exit 1
stage r2-text $D/ref/text-c4 done.json $PY $T/ref1125.py $REFARGS --out $D/ref/text-c4 --prompt-file /home/smarton/fasth3/data/t1124/c4-prompt.txt \
  --seed 42 --frames 107 || exit 1
log "all three kept"
