#!/bin/bash
# Task 1644: fetch the lossless frames (yuv) of each rendered cell from the lane to the project host, four streams
# at once (arm x seed), at nice 19 on both ends, outside the lane's lock (network only). The link gave task 1622
# 0.45-2 MB/s a stream. Touches <cell>.fetched when the four files of a cell are here.
#   fetch1644.sh <rc file of the render chain>
# Last line: FETCH1644 DONE rc=<n> (0 every cell's frames here).
set -u
LRC=${1:?rc file of the render chain}
L=${LANE1644_BOX:-yyz2-c21u08}; T=${LANE1644_DIR:-/mnt/raid/smarton/fasth3-c21u08}
R=/home/smarton/fasth3/data/t1644/out
S="ssh -o BatchMode=yes -o ConnectTimeout=15"
say() { echo "fetch1644 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
end=$(($(date +%s) + ${FETCH1644_WALL:-21600})); CELLS="fl10-768x1344:243 fl15-768x1344:362 fl10-1536x672:243 fl15-1536x672:362"
while [ $(date +%s) -lt $end ]; do
  left=0; did=0
  for C in $CELLS; do
    CELL=${C%%:*}; N=${C#*:}; SIZE=${CELL#*-}
    [ -e $R/$CELL.fetched ] && continue
    left=$((left + 1))
    [ -e $R/$CELL.small ] || continue
    pids=""
    for A in flashon-t1644-$CELL flashoff-t1644-$CELL; do
      for SEED in 42 43; do
        f=$A-ex4s-z$SIZE-n$N-f6-e-s$SEED.yuv
        timeout 2400 nice -n 19 rsync -a --partial --rsync-path="nice -n 19 rsync" -e "$S" $L:$T/out/$A/frames/$f $R/$A/frames/ &
        pids="$pids $!"
      done
    done
    ok=1; for p in $pids; do wait $p || ok=0; done
    did=1
    if [ $ok = 1 ]; then touch $R/$CELL.fetched; left=$((left - 1)); say "$CELL: frames here"; else say "$CELL: a frames file is not here yet, again on the next pass"; sleep 30; fi
  done
  [ $left = 0 ] && break
  if [ $did = 0 ]; then
    if [ -e "$LRC" ]; then
      [ ${last:-0} = 1 ] && { say "the render chain ended with $left cells not rendered"; break; }
      last=1
    else sleep 30; fi
  fi
done
left=0; for C in $CELLS; do [ -e $R/${C%%:*}.fetched ] || left=$((left + 1)); done
rc=0; [ $left = 0 ] || rc=1
say "end: $left of 4 cells without frames"
echo "FETCH1644 DONE rc=$rc"
exit $rc
