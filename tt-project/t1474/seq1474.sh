#!/bin/bash
# seq1474.sh <sequence name> <full sha> <step>...     step = <chain name>:<label>:<max jobs>:<plan>
# One arm's chains one after another, so one job of this sequence waits on blx04's broker at a time: for each step the
# input check, the CPU-only collect through fasth3-cpu, then chain1474.sh (one 600 s preemptable job, and one more per
# part kept, up to <max jobs>). A step that does not end clean stops the sequence; <sequence name>.seq has a line a step.
set -o pipefail
S=${1:?sequence}; SHA=${2:?sha}; shift 2
D=$(cd "$(dirname "$0")" && pwd); P=$(dirname $D)
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
for step in "$@"; do
  IFS=: read -r N LABEL MAXJ PLAN <<< "$step"
  [ "$(cat $D/$N.done 2>/dev/null)" != 0 ] || { echo "$N $LABEL kept before $(now)" >> $D/$S.seq; continue; }
  bash $D/run1474.sh $SHA $LABEL check "$PLAN" - || { echo "$N $LABEL input check failed $(now)" >> $D/$S.seq; echo 13 > $D/$N.done; exit 13; }
  T1205_COLLECT=1 $P/harness/bin/fasth3-cpu bash $D/run1474.sh $SHA $LABEL 570 "$PLAN" - > $D/$N.collect.log 2>&1 \
    || { echo "$N $LABEL CPU collect failed $(now): $(tail -3 $D/$N.collect.log | cut -c1-300 | tr '\n' ' ')" >> $D/$S.seq; echo 14 > $D/$N.done; exit 14; }
  echo "$N $LABEL check and collect ok, chain starts $(now)" >> $D/$S.seq
  T1474_SHA=$SHA bash $D/chain1474.sh $N $LABEL "$PLAN" - $MAXJ || true
  rc=$(cat $D/$N.done 2>/dev/null || echo none)
  echo "$N $LABEL chain ended rc=$rc $(now)" >> $D/$S.seq
  [ "$rc" = 0 ] || exit 1
done
echo "sequence $S done $(now)" >> $D/$S.seq
