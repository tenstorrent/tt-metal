#!/bin/bash
# t1427: look sheets for the worker's read of the clips (frames 8/24/120/236 of D | L | T, the frames around each
# clip's biggest mean-luma step, and for the hedgehog scene the map of frame-to-frame change). Run under
# harness/bin/fasth3-cpu: it queues behind the post step of the same task. Reads the raw exports, writes only under
# /home/smarton/fasth3/data/t1427/tmp/look. usage: look1427.sh <mo|hh>...
set -u
cd /home/smarton/fasth3/tt-metal || exit 1
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
T=/home/smarton/fasth3/data/t1427/tmp
rc=0
for s in "$@"; do
    for seed in 44 42 43; do
        [ -e "$T/look/$s-s$seed-sheet.jpg" ] || "$PY" "$T/sheet.py" "$s" "$seed" || rc=1
    done
    "$PY" "$T/steps.py" "$s" >"$T/look/steps-$s.log" 2>&1 || rc=1
    echo "$rc" >"tt-project/t1427/look-$s.done"
done
exit "$rc"
