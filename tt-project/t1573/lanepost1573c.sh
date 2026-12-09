#!/bin/bash
# t1573: lanepost1573.sh for the case found in run 6218: the lane's 1d job (extra rung 111872) packed to bucket 111616
# like 1a and its three clips equal 1a's byte for byte (frames, audio and latent sha256 of each record), so there is no
# spread arm on the lane. Picture rows of 1c against the lane's own 1a with no spread ("-"), VBench of 1a and 1c
# through fasth3-score, one result file. The FIRST note was posted by hand (lane/first.<lane>).
# Usage (blx04 side): lanepost1573c.sh <lane alias>
# Exit: 0 the result file is written (a row may miss: read it); 3 an arm has no counted label in lane1573.state.
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1573; A=${1:?lane alias}; L=/home/smarton/fasth3/data/t1573/lane-$A
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu; ST=$D/lane1573.state
PAIRS=$L/out/pairs-1573; POST=$L/post-1573; LOG=$D/lane/post-$A.log; mkdir -p $PAIRS $POST
say() { echo "[lanepost] $(date -u '+%F %T') $*"; }
lab() { grep "^$1 .* ok$" $ST 2> /dev/null | tail -n 1 | cut -d' ' -f2; }
B=$(lab 1a); C=$(lab 1c)
[ -n "$B" ] && [ -n "$C" ] || { say "an arm has no counted label in $ST"; exit 3; }
export T1526_ROOT=$L QUAL_PAIRS=$PAIRS T1573_POST=$POST T1573_ARMS=1a:$B:111616,1c:$C:111360 PYTHONDONTWRITEBYTECODE=1
$CPU $PY -I $D/time1573.py report > $L/RESULT-1573-lane.txt 2>&1; say "timing table: time1573.py rc $?"
qrc=0
QUAL_LEFT="1a $B" QUAL_RIGHT="1c $C" $CPU bash $D/qual1573.sh $C $B - >> $LOG 2>&1 || qrc=$?
say "picture rows 1c against 1a: qual1573.sh exit $qrc ($PAIRS/QUAL-1573-$C-vs-$B.txt)"
$CPU $PY -I $D/vb1573.py list $POST/vb1573.list > $POST/vb-list.txt 2>> $LOG || true
vrc=0; $P/harness/bin/fasth3-score --list $POST/vb1573.list >> $LOG 2>&1 || vrc=$?
say "vbench: fasth3-score exit $vrc (75: no scoring route took the rows)"
$CPU $PY -I $D/vb1573.py table > $POST/VBENCH-1573.txt 2>> $LOG || true
{ echo "LANEPOST1573: lane $A, arms $T1573_ARMS; seconds are this lane's own; no spread arm (1d equals 1a byte for byte)"
  cat $L/RESULT-1573-lane.txt
  echo; cat $PAIRS/QUAL-1573-$C-vs-$B.txt 2> /dev/null || echo "QUAL-1573 $C against $B: not run"
  echo; echo "VBENCH (fasth3-score exit $vrc)"; cat $POST/vb-list.txt $POST/VBENCH-1573.txt 2> /dev/null
  echo "LANEPOST1573 DONE"; } > $L/RESULT-1573.txt.tmp && mv $L/RESULT-1573.txt.tmp $L/RESULT-1573.txt
say "result: $L/RESULT-1573.txt"
