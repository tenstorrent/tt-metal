#!/bin/bash
# rows1482.sh: tables of cell pixel-ramp, then rows and tables of blx04 job 994's clips (lever B arms, fast pan pair).
# CPU only: run it through harness/bin/fasth3-cpu. Tables go to /tmp/t1482/table-*.txt.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd)
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
X=/home/smarton/fasth3/private/erosmax-colour/t1482; P9=/home/smarton/fasth3/private/erosmax-colour/t1449
F9=/home/smarton/fasth3/data/t1449/frames; O=/home/smarton/fasth3/data/t1482/out/v1th; T=/tmp/t1482
mkdir -p $T
H=v1th-ex4s-10-f8-2p-s; PAN=v1th-ex2s-10-f8-2p-s44; export T1449_X=$X
for f in pr pf; do
  T1449_PIC=$F9/ex4-first.png $PY -I $D/rule1449.py table ${H}44-a0=${H}44-$f ${H}42-a0=${H}42-$f ${H}43-a0=${H}43-$f > $T/table-$f.txt 2>&1
  T1449_PIC=$F9/ex2-first.png $PY -I $D/rule1449.py table $PAN-a0=$PAN-$f > $T/table-pan-$f.txt 2>&1
  $PY -I $D/motionrows1482.py $PAN-a0=$PAN-$f > $T/motion-$f.txt 2>&1
done
echo "RAMP TABLES DONE"
for s in 44 42 43; do cp -n $P9/rows/$H$s.json $X/rows/; done
B=v1th-ex4s-10-f8; FP=v1th-ex2fl-10-f3r1
T1449_PIC=$F9/ex4-first.png $PY -I $D/rule1449.py post $O $B-2r-s44 $B-r3-s44 $B-r4-s44 $B-2r-s42 $B-2r-s43 $B-r3-s42 || echo "post ex4 failed"
T1449_PIC=$F9/ex2-first.png $PY -I $D/rule1449.py post $O $FP-2e-s44 $FP-ec-s44 || echo "post ex2fl failed"
T1449_PIC=$F9/ex4-first.png $PY -I $D/rule1449.py table ${H}44=$B-2r-s44 ${H}42=$B-2r-s42 ${H}43=$B-2r-s43 > $T/table-2r.txt 2>&1
T1449_PIC=$F9/ex4-first.png $PY -I $D/rule1449.py table ${H}44=$B-r3-s44 ${H}42=$B-r3-s42 > $T/table-r3.txt 2>&1
T1449_PIC=$F9/ex4-first.png $PY -I $D/rule1449.py table ${H}44=$B-r4-s44 > $T/table-r4.txt 2>&1
T1449_PIC=$F9/ex2-first.png $PY -I $D/rule1449.py table $FP-2e-s44=$FP-ec-s44 > $T/table-fastpan.txt 2>&1
$PY -I $D/motionrows1482.py $FP-2e-s44=$FP-ec-s44 > $T/motion-fastpan.txt 2>&1
echo "ROWS1482 DONE"
