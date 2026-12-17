#!/bin/bash
# After the CPU rescore (detached t2055-cpuvb): the judge on the CPU rows, the CPU section, TABLE.md and the pairs folder's index.
#   tt-project/t2055/finish2055.sh      (from the project root; safe to rerun)
set -euo pipefail
cd /home/smarton/fasth3/tt-metal
T=tt-project/t2055; Q=/home/smarton/fasth3/data/t2055; P=/home/smarton/fasth3/private/fast-recipes-table
n=$(grep -l 'VB {' $Q/score/cpu-j1-*.log 2>/dev/null | wc -l)
[ "$n" = 12 ] || { echo "finish2055: $n of 12 CPU score logs have a VB line: not yet"; exit 1; }
for ARM in fast31a fast32a fast32r; do
  python3 $T/judge2055.py $ARM --forwards --vb-left "$Q/score/cpu-j1-srv-s%s.log" --vb-right "$Q/score/cpu-j1-$ARM-s%s.log" \
    > $Q/read/$ARM/judge-$ARM-cpu.txt 2>&1
  grep '^VB ' $Q/read/$ARM/judge-$ARM-cpu.txt | cut -c1-200
done
python3 $T/cpuvb2055.py --data $Q "fast31a=fast 3 + 1" "fast32a=3 + 2 (as the tree runs it)" \
  "fast32r=3 + 2 + colour step + refine sound" > $Q/read/vb-cpu.md.tmp
mv $Q/read/vb-cpu.md.tmp $Q/read/vb-cpu.md
$T/mktable2055.sh --cpu
python_env/bin/python $T/index2055.py --data $Q --pairs $P
cp $T/TABLE.md $P/TABLE.md
echo "finish2055: done"
