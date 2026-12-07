#!/bin/bash
# p686.sh: the rule's export, crops and difference videos of job 686's clips (label v1to), then one sheet beside the
# as-served clip of job 676. CPU only, one process at a time through harness/bin/fasth3-cpu.
set -u
D=$(cd "$(dirname "$0")" && pwd)
R=/home/smarton/fasth3/data/t1449; X=/home/smarton/fasth3/private/erosmax-colour/t1449; C=$X/clips
PY="/home/smarton/fasth3/tt-metal/python_env/bin/python -I"; CPU=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
for i in v1to-ex4s-10-f8-2x-s44 v1to-ex4s-10-f8-2i-s44 v1to-ex4s-10-f8-2x-s44.u v1to-ex4s-5-f8-2x-s44; do
  $CPU $PY $D/rule1449.py post $R/out/v1to $i
done
$CPU $PY $D/sheet1449.py sheet $X/stills/sheet-686.png 0,1,4,24,120 picture=$R/frames/ex4-first.png \
  served=$C/v1t-ex4s-10-f8-2x-s44.mp4 refine-only-full=$C/v1to-ex4s-10-f8-2i-s44.mp4 \
  all-full=$C/v1to-ex4s-10-f8-2x-s44.mp4 all-full-handoff=$C/v1to-ex4s-10-f8-2x-s44-u.mp4 5s-all-full=$C/v1to-ex4s-5-f8-2x-s44.mp4
echo "p686 done"
