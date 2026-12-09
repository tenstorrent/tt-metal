#!/bin/bash
# t1573: the CPU step after the lane arms (chain1573.sh's post step, on the lane's own data root): the FIRST note,
# the picture rows of 1d and 1c against the lane's own 1a (qual1573.sh), VBench through fasth3-score, one result file.
# Usage (blx04 side, after lane1573.sh): lanepost1573.sh <lane alias>
# Exit: 0 the result file is written (a row may miss: read it); 3 an arm has no counted label in lane1573.state.
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1573; A=${1:?lane alias}; L=/home/smarton/fasth3/data/t1573/lane-$A
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu; ST=$D/lane1573.state
PAIRS=$L/out/pairs-1573; POST=$L/post-1573; LOG=$D/lane/post-$A.log; mkdir -p $PAIRS $POST
say() { echo "[lanepost] $(date -u '+%F %T') $*"; }
lab() { grep "^$1 .* ok$" $ST 2> /dev/null | tail -n 1 | cut -d' ' -f2; }
B=$(lab 1a); C=$(lab 1c); S=$(lab 1d)
[ -n "$B" ] && [ -n "$C" ] && [ -n "$S" ] || { say "an arm has no counted label in $ST"; exit 3; }
export T1526_ROOT=$L QUAL_PAIRS=$PAIRS T1573_POST=$POST T1573_ARMS=1a:$B:111616,1c:$C:111360,1d:$S:111872 PYTHONDONTWRITEBYTECODE=1
if [ ! -e $D/lane/first.$A ] && v=$(nice -n 19 $PY -I $D/time1573.py first 2>> $LOG); then
  set -- $v; ld=$(grep "^1c .* ok$" $ST | tail -n 1 | grep -o 'load [0-9.]*')
  ttp note "FIRST: 1c $1 s a call against 1a $2 s on seed 44, both on lane $A ($ld in 1c's clips; task 1573, 15 s first keyframe, rung 111360 with the floor against 111616 floor off)" > $D/lane/first.$A 2>&1 || true
  say "FIRST: 1c $1 s against 1a $2 s on seed 44"
fi
for pair in "1d $S -" "1c $C $S"; do
  set -- $pair; qrc=0
  QUAL_LEFT="1a $B" QUAL_RIGHT="$1 $2" $CPU bash $D/qual1573.sh $2 $B $3 >> $LOG 2>&1 || qrc=$?
  say "picture rows $1 against 1a: qual1573.sh exit $qrc ($PAIRS/QUAL-1573-$2-vs-$B.txt)"
done
$CPU $PY -I $D/vb1573.py list $POST/vb1573.list > $POST/vb-list.txt 2>> $LOG || true
vrc=0; $P/harness/bin/fasth3-score --list $POST/vb1573.list >> $LOG 2>&1 || vrc=$?
say "vbench: fasth3-score exit $vrc (75: no scoring route took the rows)"
$CPU $PY -I $D/vb1573.py table > $POST/VBENCH-1573.txt 2>> $LOG || true
{ echo "LANEPOST1573: lane $A, arms $T1573_ARMS; seconds are this lane's own"; cat $L/RESULT-1573-lane.txt
  for l in $C $S; do echo; cat $PAIRS/QUAL-1573-$l-vs-$B.txt 2> /dev/null || echo "QUAL-1573 $l against $B: not run"; done
  echo; echo "VBENCH (fasth3-score exit $vrc)"; cat $POST/vb-list.txt $POST/VBENCH-1573.txt 2> /dev/null
  echo "LANEPOST1573 DONE"; } > $L/RESULT-1573.txt.tmp && mv $L/RESULT-1573.txt.tmp $L/RESULT-1573.txt
say "result: $L/RESULT-1573.txt"
