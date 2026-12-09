#!/bin/bash
# Task 1644, the nine-seed look at Flash first + last 10 s 768x1344 (RULE-fl10-768x1344-wide.txt, committed before
# this chain first ran): holds of the lane (lanehold1644w.sh under `ttp lock`) until seeds 45-50 are rendered in both
# arms, then the small files are fetched (clip records, the driver's mp4s, noise records, logs) and the quick read
# runs on blx04 through fasth3-cpu (quick1644.py on the driver mp4s, seeds 44, 42, 43 and 45-50).
# Launch: ttp detach wide1644 --idle-ok "waits on the yyz2-c21u08 lock" -- bash tt-project/t1644/wide1644.sh
# Last line: WIDE1644 DONE rc=<n> (0 rendered, fetched and read).
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1644
L=${LANE1644_BOX:-yyz2-c21u08}; T=${LANE1644_DIR:-/mnt/raid/smarton/fasth3-c21u08}
R=/home/smarton/fasth3/data/t1644/out; Q=/home/smarton/fasth3/data/t1644/post/wide
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
S="ssh -o BatchMode=yes -o ConnectTimeout=15"
CELL=fl10-768x1344; N=243; SIZE=768x1344; SEEDS="45 46 47 48 49 50"
say() { echo "wide1644 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
end=$(($(date +%s) + ${WIDE1644_WALL:-14400})); mkdir -p $R $Q
if [ ! -e $R/$CELL.wide.small ]; then
  holds=0; tries=0; rc=1
  while [ $holds -lt 4 ] && [ $tries -lt 200 ] && [ $(date +%s) -lt $end ]; do
    tries=$((tries + 1))
    ttp lock $L -- bash $D/lanehold1644w.sh 320; rc=$?
    say "hold try $tries: rc $rc"
    case $rc in
      0) break ;;
      7) holds=$((holds + 1)) ;;
      75|255) sleep 60 ;;
      *) break ;;
    esac
  done
  if [ $rc != 0 ]; then say "the clips are not all rendered (rc $rc)"; echo "WIDE1644 DONE rc=$rc"; exit $rc; fi
  ok=1
  for A in flashon-t1644-$CELL flashoff-t1644-$CELL; do
    mkdir -p $R/$A/noise
    for SEED in $SEEDS; do
      TOK=ex4s-z$SIZE-n$N-f6-e-s$SEED
      timeout 600 rsync -a -e "$S" $L:$T/out/$A/$A-$TOK.json $L:$T/out/$A/$A-$TOK.mp4 $R/$A/ || { say "fetch failed: $A $TOK"; ok=0; }
    done
    timeout 300 rsync -a -e "$S" $L:$T/out/$A/results.jsonl $L:$T/out/$A/times.json $L:$T/out/$A/run.log \
      $L:$T/out/$A/progress.jsonl $L:$T/out/$A/setup.jsonl $R/$A/ || say "a log file is not fetched: $A"
    timeout 300 rsync -a -e "$S" "$L:$T/out/$A/noise/*.json" $R/$A/noise/ || say "no noise record fetched: $A"
  done
  [ $ok = 1 ] || { say "small files not all here"; echo "WIDE1644 DONE rc=1"; exit 1; }
  touch $R/$CELL.wide.small; say "small files here"
fi
# WIDE1644_QUICK=0: stop after the fetch (the quick read then runs as a step of its own, which waits for blx04 to be free).
if [ "${WIDE1644_QUICK:-1}" != 1 ]; then say "quick read left out (WIDE1644_QUICK=0)"; echo "WIDE1644 DONE rc=0"; exit 0; fi
$P/harness/bin/fasth3-cpu $PY -I $D/quick1644.py $CELL mp4 $Q 44,42,43,45,46,47,48,49,50 > $Q/quick.log 2>&1; rc=$?
say "quick read rc $rc ($Q/QUICK.txt)"
echo "WIDE1644 DONE rc=$rc"
exit $rc
