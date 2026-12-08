#!/bin/bash
# launch1456w.sh: waits for task 1442's build marker, runs the input check and the CPU-only collect of every arm, then
# becomes the chain (chain1456w.sh) that submits the ONE broker job. Nothing touches the device before the chain's submit.
# launch1456w.sh <full sha> <chain name> <label wx<k>> <plan> [max jobs, default 3]
set -o pipefail
SHA=${1:?sha}; N=${2:?name}; LABEL=${3:?label}; PLANS=${4:?plans}; MAXJ=${5:-3}
D=$(cd "$(dirname "$0")" && pwd); P=$(dirname $D); M=$P/t1442/build1442.done
n=0
while [ ! -e $M ] && [ $n -lt 120 ]; do n=$((n + 1)); sleep 30; done
[ "$(cat $M 2>/dev/null)" = 0 ] || { echo "launch1456w: task 1442's build did not end clean (marker: $(cat $M 2>/dev/null || echo "none after $((n / 2)) min"))"; exit 3; }
IFS=, read -ra LS <<< "$LABEL"; IFS=/ read -ra PS <<< "$PLANS"   # several labels in a row: label,label and plan/plan
: > $D/$N.collect.log
for i in "${!LS[@]}"; do
  bash $D/job1456w.sh $SHA ${LS[$i]} check "${PS[$i]}" - || { echo "launch1456w: input check failed (${LS[$i]})"; exit 13; }
  T1205_COLLECT=1 $P/harness/bin/fasth3-cpu bash $D/job1456w.sh $SHA ${LS[$i]} 570 "${PS[$i]}" - >> $D/$N.collect.log 2>&1 \
    || { echo "launch1456w: CPU collect failed (${LS[$i]}): $(tail -3 $D/$N.collect.log | cut -c1-300)"; exit 14; }
done
echo "launch1456w: check and collect ok $(TZ=America/Los_Angeles date '+%H:%M PST'); starting the chain"
T1463_SHA=$SHA exec bash $D/chain1456w.sh $N $LABEL "$PLANS" - $MAXJ
