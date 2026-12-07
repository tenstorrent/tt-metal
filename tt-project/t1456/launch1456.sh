#!/bin/bash
# launch1456.sh: waits for task 1442's build marker, runs the input check and the CPU-only collect of both arms, then
# becomes the chain (chain1456.sh) that submits the ONE broker job. Nothing touches the device before the chain's submit.
# launch1456.sh <full sha> <chain name> flashx<k> <S plan>+<O plan> [max jobs, default 3]
set -o pipefail
SHA=${1:?sha}; N=${2:?name}; LABEL=${3:?label}; PLANS=${4:?plans}; MAXJ=${5:-3}
D=$(cd "$(dirname "$0")" && pwd); P=$(dirname $D); M=$P/t1442/build1442.done
n=0
while [ ! -e $M ] && [ $n -lt 120 ]; do n=$((n + 1)); sleep 30; done
[ "$(cat $M 2>/dev/null)" = 0 ] || { echo "launch1456: task 1442's build did not end clean (marker: $(cat $M 2>/dev/null || echo "none after $((n / 2)) min"))"; exit 3; }
bash $D/job1456.sh $SHA $LABEL check "$PLANS" - || { echo "launch1456: input check failed"; exit 13; }
T1205_COLLECT=1 $P/harness/bin/fasth3-cpu bash $D/job1456.sh $SHA $LABEL 570 "$PLANS" - > $D/$N.collect.log 2>&1 \
  || { echo "launch1456: CPU collect failed: $(tail -3 $D/$N.collect.log | cut -c1-300)"; exit 14; }
echo "launch1456: check and collect ok $(TZ=America/Los_Angeles date '+%H:%M PST'); starting the chain"
T1456_SHA=$SHA exec bash $D/chain1456.sh $N $LABEL "$PLANS" - $MAXJ
