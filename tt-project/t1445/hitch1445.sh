#!/bin/bash
# hitch1445.sh <out.txt> <sheet dir> <clip.yuv>...: the hitch read of tracking-shot clips (CPU only, read-only on the clips):
# look3.py's row (frame step over the clip's median at frames 28, 52, 76, ... beside the neighbours, the largest step, mean luma),
# top.py's 8 largest steps, and one sheet per clip at frames 28, 52, 76 (hitchsheet.py). Limit 1.61; served s44 1.29;
# arm A on main 1.94 / 1.84 / 1.59 (seeds 44 / 42 / 43, 6 forwards).
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; S=/home/smarton/fasth3/data/t1445/scratch
CPU=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
out=$1; sheets=$2; shift 2; mkdir -p "$sheets"; : > "$out.tmp"
for y in "$@"; do
    [ -s "$y" ] || { echo "hitch: no $y" >> "$out.tmp"; continue; }
    n=$(basename "$y" .yuv)
    { echo "== $n"; $CPU $PY -I $S/look3.py "$y" 2>&1 | tail -n 12; $CPU $PY -I $S/top.py "$y" 2>&1 | tail -n 4
      $CPU $PY -I $S/hitchsheet.py "$y" "$sheets/hitch-$n.jpg" 28 52 76 2>&1 | tail -n 2; echo "sheet: $sheets/hitch-$n.jpg"; } >> "$out.tmp"
done
mv "$out.tmp" "$out"
