#!/bin/bash
# t1457: retry_when of the wait on the push that push.sh started. Read-only; run from the project root.
# Exit 1 (the same line each time): the push still runs (its lock turn, the load gate, its checks), or it gave up on
# the ltx-rt push lock (exit 75) and another push still holds that lock.
# Exit 0: the push landed (after-push.sh then posts the notes and ends the task); or it gave up on the lock and the
# lock is free now (a run starts it again with push.sh); or it ended some other way (a run reads its log).
P=/home/smarton/fasth3/tt-metal; S=/home/smarton/fasth3/data/t1457; TTP=$P/tt-project/harness/bin/ttp
WAIT="t1457: the push of 297e7379abb5 to ltx-rt has not ended, or it gave up on the ltx-rt push lock and that lock is still held"
[ -s $S/push.marker ] || { echo "$WAIT (no marker yet)"; exit 1; }
m=$(cat $S/push.marker); mf=$m; [ -f "$mf" ] || mf=$P/tt-project/state/pushes/$m.json
out=$($TTP push --result "$m" --pushed 2>&1); rc=$?
case $rc in
  0) echo "t1457: the push landed"; exit 0;;
  1) echo "$WAIT"; exit 1;;
  3) ex=$(python3 -c "
import json, sys
print(json.load(open(sys.argv[1])).get('exit'))" "$mf" 2>/dev/null)
     if [ "$ex" = 75 ]; then
       if $TTP push --free >/dev/null 2>&1; then
         echo "t1457: the push gave up on the ltx-rt push lock (exit 75) and the lock is free now: start it again"; exit 0
       fi
       echo "$WAIT"; exit 1
     fi
     echo "t1457: the push ended without landing (exit ${ex:-unknown}): read its log"; echo "$out" | tail -3; exit 0;;
  *) echo "t1457: ttp push --result gave rc $rc"; echo "$out" | tail -3; exit $rc;;
esac
