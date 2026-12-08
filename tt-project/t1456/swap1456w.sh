#!/bin/bash
# swap1456w.sh: task 1456, the swap job of task 1463 once more on the exact land head (update of 23:20 PST 12-07):
# launch1456w.sh (input check, CPU collect with the mesh proof, then the chain's ONE 600 s preemptable broker job), then
# the rows (task 1463's post1463.py pairs, read only, and rows1456w.py) and, only when every row is as expected, the
# note "ROWS flash land-head fix" in 2 parts. Any other end: a non-zero exit, and a model run reads it.
# Run detached: ttp detach <name> --idle-ok "waits on the blx04 broker" -- bash swap1456w.sh
# exit: 0 rows as expected and the note sent; 20 launch or chain failed; 21 a record is missing; 22 a row is not as
# expected; 23 a note was not sent.
set -o pipefail
SHA=297e7379abb5fa9e4d31004895664834fcf8151a; N=w1; LABEL=wx1
PLAN=hex4s-n243-f8-e-s44-H0,swapf,ex4s-n243-f6-e-s44-F1,swaph,hex4s-n243-f8-e-s44-H1,swapf,ex4s-n243-f6-e-s44-F2
D=$(cd "$(dirname "$0")" && pwd); P=$(dirname $D); Q=/home/smarton/fasth3/data/t1456; O=$Q/out/flashw1; R=$Q/postw
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
H=hex4s-n243-f8-e-s44; E=ex4s-n243-f6-e-s44
now() { TZ=America/Los_Angeles date '+%F %H:%M PST'; }
mkdir -p $R/tmp
[ ! -e $R/sent.ok ] || { echo "swap1456w: the note was sent before ($(cat $R/sent.ok))"; exit 0; }
if [ ! -e $R/rows.ok ]; then
  if [ "$(cat $D/$N.done 2>/dev/null)" != 0 ] || [ ! -e $O/arm.ok ]; then
    bash $D/launch1456w.sh $SHA $N $LABEL "$PLAN" 1; rc=$?
    echo "swap1456w: launch and chain ended rc $rc, chain result $(cat $D/$N.done 2>/dev/null || echo none) $(now)"
    [ $rc = 0 ] && [ "$(cat $D/$N.done 2>/dev/null)" = 0 ] || exit 20
  fi
  [ -e $O/arm.ok ] && [ -s $O/wayback.json ] || { echo "swap1456w: no arm.ok or wayback.json in $O"; exit 21; }
  PAIRS=("H1-vs-H0=$O/frames/flashw1-$H-H1.yuv=$O/frames/flashw1-$H-H0.yuv=$O/flashw1-$H-H1.rows.npy=$O/flashw1-$H-H0.rows.npy"
    "F2-vs-F1=$O/frames/flashw1-$E-F2.yuv=$O/frames/flashw1-$E-F1.yuv=$O/flashw1-$E-F2.rows.npy=$O/flashw1-$E-F1.rows.npy")
  $CPU $PY -I $P/t1463/post1463.py pairs $R/tmp/pairs.json "${PAIRS[@]}" > $R/tmp/pairs.out 2> $R/pairs.err </dev/null \
    && mv -f $R/tmp/pairs.json $R/pairs.json || { echo "swap1456w: pairs failed: $(tail -2 $R/pairs.err | cut -c1-300)"; exit 21; }
  $CPU $PY -I $D/rows1456w.py $O $R $D $N $SHA 2> $R/rows.err </dev/null || { echo "swap1456w: a row is not as expected (see $R/summary.txt, $R/rows.err)"; exit 22; }
  now > $R/rows.ok
  rm -rf $O/frames   # the lossless frames go only after clean rows; latents, mp4 and records stay
fi
for i in 1 2; do
  [ ! -e $R/sent$i.ok ] || continue
  f=$R/note$i.txt; [ $i = 2 ] || f=$D/note1-w.txt
  n=$(wc -m < $f); [ "$n" -gt 0 ] && [ "$n" -lt 1100 ] || { echo "swap1456w: note part $i has $n characters"; exit 23; }
  ttp note "$(cat $f)" > $R/note$i.out 2>&1 || { echo "swap1456w: note part $i not sent: $(tail -2 $R/note$i.out | cut -c1-300)"; exit 23; }
  now > $R/sent$i.ok
done
now > $R/sent.ok; echo "swap1456w: rows as expected, the note is sent $(now)"; cat $R/summary.txt
