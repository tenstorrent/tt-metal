#!/usr/bin/env bash
# Task 1317: the CPU steps after the head-dip job (exports, rows, B check, crops, table, page). Each step skips what
# is already there, so a cut run goes on where it stopped. Run as: harness/bin/fasth3-cpu bash tt-project/t1317/post1317.sh
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
X="${T1317_X:-/home/smarton/fasth3/private/head-dip}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$X"
rc=0
for step in ${*:-export rows check look table page}; do
    echo "== $step $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
    "$PY" -I "$HERE/measure1317.py" "$step" > "$X/post-$step.log" 2>&1 || { rc=$?; echo "step $step failed rc=$rc"; tail -n 15 "$X/post-$step.log"; break; }
    tail -n 3 "$X/post-$step.log" | cut -c1-300
done
echo "post1317 rc=$rc $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
exit "$rc"
