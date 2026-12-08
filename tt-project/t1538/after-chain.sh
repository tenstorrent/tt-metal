#!/bin/bash
# Task 1538: after the chain ends, the rows (measure1534.py, task 1534's script unchanged), the pairs, crops and
# strips (extras1538.py) of its clips. CPU only, through fasth3-cpu, one process at a time.
# Both scripts read the pipeline's packing.py two folders above themselves, so they run from a copy inside this
# task's tree (ltx-rt 48f9f6a47a13), not from the project root, whose packing.py differs.
# Arm S missing from the job's folder (it is the plan's last arm): task 1534's arm S clips of blx04 job 213 are
# copied in, and the file S-from-job213 says so.
# Usage: after-chain.sh [LABEL]
D=$(cd "$(dirname "$0")" && pwd)
O=/home/smarton/fasth3/data/t1538/out/${1:-v1tl}; REF=/home/smarton/fasth3/data/t1534/out/v1tl
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1538-tree
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
[ -e $D/chain1538.done ] || { echo "T1538 the chain has not ended"; exit 1; }
[ "$(git -C $W rev-parse --short=12 HEAD)" = 48f9f6a47a13 ] || { echo "T1538 no tree at $W"; exit 1; }
for clip in clip4 clip5; do
  [ -e $O/S-$clip.mp4 ] && [ -e $O/S-$clip.json ] && continue
  cp $REF/S-$clip.mp4 $REF/S-$clip.json $O/ && echo "S-$clip: task 1534's clip of blx04 job 213" >> $O/S-from-job213 ||
    { echo "T1538 no arm S clip for $clip"; exit 1; }
done
ARMS=S; for a in T R; do [ ! -e $O/$a-clip4.mp4 ] && [ ! -e $O/$a-clip5.mp4 ] || ARMS=$ARMS,$a; done
mkdir -p $W/tt-project/t1538/in && cp $D/measure1534.py $D/extras1538.py $W/tt-project/t1538/ &&
  cp $D/in/mid.jpg $D/in/last.jpg $W/tt-project/t1538/in/ || { echo "T1538 copy into the tree failed"; exit 1; }
$CPU $PY $W/tt-project/t1538/measure1534.py $O $ARMS > $O/measure.log 2>&1 ||
  { echo "T1538 measure failed: $(tail -2 $O/measure.log)"; exit 1; }
$CPU $PY $W/tt-project/t1538/extras1538.py $O $ARMS $REF > $O/extras.log 2>&1 ||
  { echo "T1538 extras failed: $(tail -2 $O/extras.log)"; exit 1; }
echo "T1538 rows, sheets, pairs, crops and strips of arms $ARMS written under $O (chain fault: $(cat $D/chain1538.done))"
