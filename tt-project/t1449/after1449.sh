#!/bin/bash
# after1449.sh <chain> <the chain's rc file>: the rule's rows of the head job without a model wake.
# Waits for chain <chain> to end (its .done file, or the rc file of its detached run), then, CPU only and one process
# at a time through harness/bin/fasth3-cpu: rule1449.py post on every clip of out/v1to and out/v1th (the motion
# scene against its own picture, in its own folder), the rule's tables of the fix arms against as served from the
# same noise, the motion lines, one sheet per recipe and the gain-or-shift rows of seed 44.
# Output: /home/smarton/fasth3/data/t1449/rows/fix-*.txt; pictures under the private folder's stills/.
# The lossless frames stay until the wake has read the rows (it deletes them).
set -u
D=$(cd "$(dirname "$0")" && pwd); N=${1:?chain}; RC=${2:?rc file}
R=/home/smarton/fasth3/data/t1449; X=/home/smarton/fasth3/private/erosmax-colour/t1449
PY="/home/smarton/fasth3/tt-metal/python_env/bin/python -I"; CPU=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
while [ ! -e "$D/$N.done" ] && [ ! -e "$RC" ]; do sleep 20; done
sleep 30 # the chain's own post step takes its turn first
mkdir -p $R/rows
ids() { for y in $R/out/$1/$1-$2*.yuv; do [ -e "$y" ] && basename "$y" .yuv; done; }
post() { # <label>: one call per clip, so a broken clip costs only its own rows
  for i in $(ids $1 ex4); do $CPU $PY $D/rule1449.py post $R/out/$1 $i >> $R/rows/fix-post.txt 2>&1; done
  for i in $(ids $1 ex2); do
    T1449_X=$X/motion T1449_PIC=$R/frames/ex2-first.png $CPU $PY $D/rule1449.py post $R/out/$1 $i >> $R/rows/fix-post.txt 2>&1
  done
}
post v1th
pairs() { for s in 44 42 43; do [ -e $X/rows/v1th-$1-$3-s$s.json ] && [ -e $X/rows/v1th-$1-$2-s$s.json ] && echo -n "v1th-$1-$2-s$s=v1th-$1-$3-s$s "; done; }
for m in ch cp; do
  P=$(pairs ex4s-10-f8 2p $m)
  [ -n "$P" ] && $CPU $PY $D/rule1449.py table $P > $R/rows/fix-two-pass-$m.txt 2>&1
  if [ -e $X/motion/rows/v1th-ex2s-10-f8-$m-s44.json ]; then
    Q="v1th-ex2s-10-f8-2p-s44=v1th-ex2s-10-f8-$m-s44"
    T1449_X=$X/motion T1449_PIC=$R/frames/ex2-first.png $CPU $PY $D/rule1449.py table $Q > $R/rows/fix-motion-$m.txt 2>&1
    T1449_X=$X/motion T1449_PIC=$R/frames/ex2-first.png $CPU $PY $D/rule1449.py motion $Q >> $R/rows/fix-motion-$m.txt 2>&1
  fi
done
for m in eh ep; do
  P=$(pairs ex4fl-10-f3r1 2e $m)
  [ -n "$P" ] && $CPU $PY $D/rule1449.py table $P > $R/rows/fix-fast-$m.txt 2>&1
done
C=$X/clips; O=$R/out/v1th; S=0,1,4,24,120
[ -e $C/v1th-ex4s-10-f8-ch-s44.mp4 ] && $CPU $PY $D/sheet1449.py sheet $X/stills/sheet-fix-two-pass-s44.png $S \
  picture=$R/frames/ex4-first.png served=$C/v1th-ex4s-10-f8-2p-s44.mp4 handoff=$C/v1th-ex4s-10-f8-ch-s44.mp4 \
  picture-mode=$C/v1th-ex4s-10-f8-cp-s44.mp4 >> $R/rows/fix-post.txt 2>&1
[ -e $C/v1th-ex4fl-10-f3r1-eh-s44.mp4 ] && $CPU $PY $D/sheet1449.py sheet $X/stills/sheet-fix-fast-s44.png $S \
  picture=$R/frames/ex4-first.png served=$C/v1th-ex4fl-10-f3r1-2e-s44.mp4 handoff=$C/v1th-ex4fl-10-f3r1-eh-s44.mp4 \
  picture-mode=$C/v1th-ex4fl-10-f3r1-ep-s44.mp4 >> $R/rows/fix-post.txt 2>&1
for m in ch cp; do
  [ -e $O/v1th-ex4s-10-f8-$m-s44.yuv ] && $CPU $PY $D/sheet1449.py gain $O/v1th-ex4s-10-f8-2p-s44.yuv \
    $O/v1th-ex4s-10-f8-$m-s44.yuv 0,1,4,8,24,120 $X/stills/gain-fix-$m-s44.png > $R/rows/fix-gain-$m.txt 2>&1
done
echo "after1449 head: $(ls $X/rows 2>/dev/null | grep -c v1th) head rows" > $R/rows/fix-after.head
post v1to
echo "after1449: $(ls $R/rows/fix-*.txt 2>/dev/null | wc -l) files, $(ls $X/rows 2>/dev/null | grep -c v1th) head rows" | tee $R/rows/fix-after.done
