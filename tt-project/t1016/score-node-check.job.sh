#!/bin/bash
# t1016: the job of the CPU-only pre-check of an exabox node for scoring (seconds, no device use): the scoring
# environment loads from /data/smarton/fasth3, the runner is readable, CPUs, memory. Last line SCORE_CHECK_OK <node>.
set -eu
F=/data/smarton/fasth3
echo "node=$(hostname -s) cpus=$(nproc) mem_avail_g=$(awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo) load=$(cut -d' ' -f1 /proc/loadavg)"
[ "$(nproc)" -ge 48 ] || { echo "SCORE_CHECK_FAILED fewer than 48 CPUs (the runner scores 24 clip parts with 2 threads each)"; exit 1; }
test -r $F/bin/fh-score-run.py
timeout 100 $F/vbench_env/bin/python -c "import torch, cv2, numpy, importlib.util as u; print('env ok: torch', torch.__version__, 'vbench', bool(u.find_spec('vbench')))"
echo "SCORE_CHECK_OK $(hostname -s)"
