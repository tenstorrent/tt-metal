#!/bin/bash
# t1472 step 4, stage split of the clip-start luma (rule line c): stage1472.py on the CPU through fasth3-cpu, one unit
# per call so the task's other CPU steps can take turns. Resumable: finished units are skipped. Kills nothing.
#   bash stage1472.sh [unit ...]      (default: all units in the order below)
set -u
cd /tmp || exit 1
ROOT=/home/smarton/fasth3/tt-metal
OUT=/home/smarton/fasth3/data/t1472/stage
PYR=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
mkdir -p "$OUT"
[ $# -gt 0 ] || set -- dev enc lat m:R:c0 y:R:c0 m:S:c0 y:S:c0 still k:R:c0 m:R:c1 m:S:c1 m:R:c6 m:S:c6
for u in "$@"; do
    "$ROOT/tt-project/harness/bin/fasth3-cpu" "$PYR" -I -B "$ROOT/tt-project/t1472/stage1472.py" "$OUT" "$u" rows </dev/null \
        || { echo "[stage $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')] FAILED $u"; exit 4; }
    echo "[stage $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')] unit $u done"
done
echo "stage done at $(TZ=America/Los_Angeles date '+%F %H:%M %Z')" > "$OUT/stage.done"
