#!/bin/bash
# Task 2058: one blx04 broker job that holds both arms of the 10 s HyperFlow Sol pair, so their seconds come from one
# submit: his tree with his Sol settings (arm phs<N>), then our tree with his Sol settings (arm poc<N>), same cases,
# seeds and start noise. N is the submit's try: every submit renders both arms again (no row is carried over).
#   pairjob2058.sh <pt|pe> <budget seconds>      pt = text, pe = first + last
# Exit 0 = both arms complete in this one submit, 7 = send again, 6 = not complete in 3 submits.
set -uo pipefail
START=$(date +%s)
PHASE=${1:?phase}; BUDGET=${2:?budget}
Q=/home/smarton/fasth3/data/t2058; D=$Q/job; P=$Q/out/pair
case $PHASE in pt|pe) ;; *) echo "pairjob2058: unknown phase $PHASE"; exit 2;; esac
mkdir -p $P
[ -e $P/complete-$PHASE ] && { echo "pairjob2058: $PHASE complete already: $(cat $Q/pair-$PHASE.done 2>/dev/null)"; exit 0; }
[ -e $P/failed-$PHASE ] && { echo "pairjob2058: $PHASE failed earlier: $(head -c 300 $P/failed-$PHASE)"; exit 6; }
N=$(( $(cat $Q/pair-$PHASE.tries 2>/dev/null || echo 0) + 1 ))
if [ $N -gt 3 ]; then echo "the pair was not complete in 3 submits" > $P/failed-$PHASE; cat $P/failed-$PHASE; exit 6; fi
echo $N > $Q/pair-$PHASE.tries
JOB=${BROKER_JOB_TAG:-${TT_DEVICE_MCP_JOB_TAG:-nojob}}; JOB=${JOB%%-*}
trap 'touch $Q/out/phs$N/stop $Q/out/poc$N/stop 2>/dev/null' TERM INT
bash $D/job2058.sh phs$N $PHASE 300; a=$?
left=$((BUDGET - ($(date +%s) - START))); b=none
if [ $a = 0 ] && [ $left -ge 150 ]; then bash $D/job2058.sh poc$N $PHASE $left; b=$?; fi
echo "pairjob2058: $PHASE try $N job $JOB: his arm exit $a, our arm exit $b, $(( $(date +%s) - START )) s"
if [ $a = 0 ] && [ "$b" = 0 ]; then
  echo "try $N broker job $JOB arms phs$N poc$N" > $Q/pair-$PHASE.done; echo "$JOB" > $P/complete-$PHASE; exit 0
fi
if [ $N -ge 3 ]; then echo "the pair was not complete in 3 submits (last: his arm exit $a, our arm exit $b)" > $P/failed-$PHASE; exit 6; fi
exit 7
