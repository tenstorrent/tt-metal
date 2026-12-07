#!/bin/bash
# t1440 post step (CPU only, through fasth3-cpu): exports in both encode classes, the rows of RULE.txt, 2x crops, pair
# videos. post1440.sh [<kept clips dir> [<out dir> [<length> ...]]]   Safe to rerun: finished files are skipped.
cd /home/smarton/fasth3/tt-metal || exit 2
T=tt-project/t1440; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=tt-project/harness/bin/fasth3-cpu
SRC=${1:-/home/smarton/fasth3/data/t1440/out/clips}; OUT=${2:-/home/smarton/fasth3/private/blur-olderos/twin}
[ $# -ge 2 ] && shift 2 || shift $#
mkdir -p "$OUT/clips" "$OUT/pairs"
$CPU $PY -I $T/export1440.py "$SRC" "$OUT/clips" || { echo "POST1440 export failed"; exit 3; }
$CPU $PY -I $T/measure1440.py "$OUT/clips" $T/windows.json "$OUT" "$@" || { echo "POST1440 measure failed"; exit 4; }
$CPU bash $T/pairs1440.sh "$OUT/clips" "$OUT/pairs" "$@" || { echo "POST1440 pairs failed"; exit 5; }
echo "POST1440 done: $OUT"
