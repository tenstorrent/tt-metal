#!/bin/bash
# task 2065: host-side rows and pairs of one phase (st or se), one process at a time through fasth3-cpu.
# measures (PSNR, still-area difference, luma, sound, pictures) -> background stability (bgstab, luma plane of the
# raw frames) -> side-by-side clips. Marker: $Q/out/post-<phase>.done
set -u
PHASE=${1:?phase st|se}
Q=/home/smarton/fasth3/data/t2065; S=$(cd "$(dirname "$0")" && pwd)
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
BG=/home/smarton/fasth3/tt-metal/tt-project/t990/bgstab.py
D58=/home/smarton/fasth3/data/t2058/out/ohd
case $PHASE in st) C=st1-n243-t;; se) C=ex4-n243-e;; *) echo "post2065: phase $PHASE"; exit 2;; esac
[ -e $Q/out/complete-$PHASE ] || { echo "post2065: $PHASE not complete"; exit 3; }
O=$Q/out/$PHASE-$(cut -d' ' -f2 $Q/out/complete-$PHASE)
echo "post2065 $PHASE: measures $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
$CPU $PY $S/measure2065.py $PHASE || echo "post2065: measures rc $?"
PAIRS=$Q/out/bg-$PHASE.pairs; : > $PAIRS
for arm in nosink sink; do for s in 42 43 44; do
  echo "$arm-s$s $D58/frames/ohd-$C-s$s.yuv $O/frames/$arm-$C-s$s.yuv" >> $PAIRS
done; done
echo "post2065 $PHASE: bgstab $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
rm -f $Q/out/bg-$PHASE.jsonl
$CPU $PY $BG --pairs $PAIRS --yplane --size 1344x768 --cell $PHASE --out $Q/out/bg-$PHASE.jsonl --viz $Q/out/bg-$PHASE-viz \
  > $Q/out/bg-$PHASE.log 2>&1 || echo "post2065: bgstab rc $?"
for s in 42 43 44; do
  echo "post2065 $PHASE: pair s$s $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
  $CPU $PY $S/pair2065.py $PHASE $s 2>&1 | tail -n 3 || echo "post2065: pair s$s rc $?"
done
touch $Q/out/post-$PHASE.done
echo "post2065 $PHASE: done $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
