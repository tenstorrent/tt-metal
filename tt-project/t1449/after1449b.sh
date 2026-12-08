#!/bin/bash
# after1449b.sh <chain> <the chain's rc file>: the rule's rows of a job on two modes of MINIMAX_H3_REFINE_COLOR,
# without a model wake. Unset, the round is fix2: modes frame0 and frame0-smooth, arms c0 / cs two-pass and
# e0 / es fast. Another round: T1449_ROUND=<name> T1449_TWO="<arm> <arm>" T1449_FAST="<arm> <arm>"
# T1449_MODES="<mode> <mode>" (the sheets' labels, in the arms' order).
# Waits for chain <chain> to end, then, CPU only and one process at a time through harness/bin/fasth3-cpu:
# rule1449.py post on every new clip of out/v1th (the motion scene against its own picture, in its own folder), the
# rule's tables against chain jc's as-served rows of the same noise (job 694; not rendered again), the same tables
# against chain jc's handoff rows, the motion lines and one sheet per recipe.
# Output: /home/smarton/fasth3/data/t1449/rows/<round>-*.txt; pictures under the private folder's stills/.
# The lossless frames stay until the wake has read the rows (it deletes them).
set -u
D=$(cd "$(dirname "$0")" && pwd); N=${1:?chain}; RC=${2:?rc file}
R=/home/smarton/fasth3/data/t1449; X=/home/smarton/fasth3/private/erosmax-colour/t1449
F=${T1449_ROUND:-fix2}; read -r A1 A2 <<< "${T1449_TWO:-c0 cs}"; read -r E1 E2 <<< "${T1449_FAST:-e0 es}"
read -r M1 M2 <<< "${T1449_MODES:-frame0 frame0-smooth}"
PY="/home/smarton/fasth3/tt-metal/python_env/bin/python -I"; CPU=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
while [ ! -e "$D/$N.done" ] && [ ! -e "$RC" ]; do sleep 20; done
sleep 30 # the chain's own post step takes its turn first
mkdir -p $R/rows
ids() { for y in $R/out/v1th/v1th-$1*.yuv; do [ -e "$y" ] && basename "$y" .yuv; done | grep -E -- "-($A1|$A2|$E1|$E2)-"; }
for i in $(ids ex4); do $CPU $PY $D/rule1449.py post $R/out/v1th $i >> $R/rows/$F-post.txt 2>&1; done
for i in $(ids ex2); do
  T1449_X=$X/motion T1449_PIC=$R/frames/ex2-first.png $CPU $PY $D/rule1449.py post $R/out/v1th $i >> $R/rows/$F-post.txt 2>&1
done
pairs() { for s in 44 42 43; do [ -e $X/rows/v1th-$1-$3-s$s.json ] && [ -e $X/rows/v1th-$1-$2-s$s.json ] && echo -n "v1th-$1-$2-s$s=v1th-$1-$3-s$s "; done; }
for m in $A1 $A2; do
  P=$(pairs ex4s-10-f8 2p $m)
  [ -n "$P" ] && $CPU $PY $D/rule1449.py table $P > $R/rows/$F-two-pass-$m.txt 2>&1
  P=$(pairs ex4s-10-f8 ch $m)  # beside: the base of this table is handoff, whatever its lines call it
  [ -n "$P" ] && $CPU $PY $D/rule1449.py table $P > $R/rows/$F-two-pass-$m-against-handoff.txt 2>&1
  if [ -e $X/motion/rows/v1th-ex2s-10-f8-$m-s44.json ]; then
    Q="v1th-ex2s-10-f8-2p-s44=v1th-ex2s-10-f8-$m-s44"
    T1449_X=$X/motion T1449_PIC=$R/frames/ex2-first.png $CPU $PY $D/rule1449.py table $Q > $R/rows/$F-motion-$m.txt 2>&1
    T1449_X=$X/motion T1449_PIC=$R/frames/ex2-first.png $CPU $PY $D/rule1449.py motion $Q >> $R/rows/$F-motion-$m.txt 2>&1
  fi
done
for m in $E1 $E2; do
  P=$(pairs ex4fl-10-f3r1 2e $m)
  [ -n "$P" ] && $CPU $PY $D/rule1449.py table $P > $R/rows/$F-fast-$m.txt 2>&1
done
C=$X/clips; S=0,1,4,24,120
for s in 44 42 43; do
  [ -e $C/v1th-ex4s-10-f8-$A1-s$s.mp4 ] && $CPU $PY $D/sheet1449.py sheet $X/stills/sheet-$F-two-pass-s$s.png $S \
    picture=$R/frames/ex4-first.png served=$C/v1th-ex4s-10-f8-2p-s$s.mp4 handoff=$C/v1th-ex4s-10-f8-ch-s$s.mp4 \
    $M1=$C/v1th-ex4s-10-f8-$A1-s$s.mp4 $M2=$C/v1th-ex4s-10-f8-$A2-s$s.mp4 >> $R/rows/$F-post.txt 2>&1
done
[ -e $C/v1th-ex4fl-10-f3r1-$E1-s44.mp4 ] && $CPU $PY $D/sheet1449.py sheet $X/stills/sheet-$F-fast-s44.png $S \
  picture=$R/frames/ex4-first.png served=$C/v1th-ex4fl-10-f3r1-2e-s44.mp4 handoff=$C/v1th-ex4fl-10-f3r1-eh-s44.mp4 \
  $M1=$C/v1th-ex4fl-10-f3r1-$E1-s44.mp4 $M2=$C/v1th-ex4fl-10-f3r1-$E2-s44.mp4 >> $R/rows/$F-post.txt 2>&1
echo "after1449b: $(ls $R/rows/$F-*.txt 2>/dev/null | wc -l) files, $(ls $X/rows $X/motion/rows 2>/dev/null | grep -cE -- "-($A1|$A2|$E1|$E2)-") $F rows" | tee $R/rows/$F-after.done
