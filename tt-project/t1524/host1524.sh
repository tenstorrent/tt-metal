#!/bin/bash
# t1524 step 2, decode stage of frame 0 on the CPU: host1524.py through fasth3-cpu, one unit per call (one process at a
# time, 4 threads, nice 19). Resumable: a finished unit is read from its file. Kills nothing.
#   bash host1524.sh [unit ...]
set -u
cd /tmp || exit 1
ROOT=/home/smarton/fasth3/tt-metal
OUT=/home/smarton/fasth3/data/t1524/host
PYR=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
mkdir -p "$OUT"
[ $# -gt 0 ] || set -- ramp anc y:lxr-fl hold:lxr-fl y:lx-fl m:lxr-fl
for u in "$@"; do
    "$ROOT/tt-project/harness/bin/fasth3-cpu" "$PYR" -I -B "$ROOT/tt-project/t1524/host1524.py" "$OUT" "$u" </dev/null \
        || { echo "[host $(TZ=America/Toronto date '+%H:%M:%S %Z')] FAILED $u"; exit 4; }
    echo "[host $(TZ=America/Toronto date '+%H:%M:%S %Z')] unit $u done"
done
echo "host done at $(TZ=America/Toronto date '+%F %H:%M %Z')" > "$OUT/host.done"
