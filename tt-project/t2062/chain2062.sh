#!/bin/bash
# Task 2062 chain on the project host (the fallback box): bash chain2062.sh <name> <job>:<tries> ...
# A step is one job of drive2062.py (j1, j2, j3; run2062.sh, every arm of a job in the same job). It is sent again as
# <job>-<next try>, into the same out/<job> folder (the cells that ended are skipped), while its job ends with 7
# (stopped for a user's job or out of time), at most <tries> times.
# Jobs go through the blx04 broker by blx04-submit.sh, one at a time, each ending by itself inside 600 s.
# Coordinator update 03:10 PST 12-17: sent now with the same promised time as task 2058's chain (07:15); the submit
# script's own order decides between the two. T2062_AFTER=<file> waits for that file first (at most T2062_AFTER_MIN
# minutes: then exit 75). Before each job the route to yyz2-c21u08 is tested once and logged (the jobs stay on blx04:
# one box for all rows, beside task 2055's). Each job that ends sends a `ttp progress report result`.
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
NAME=${1:?name}; shift
Q=/home/smarton/fasth3/data/t2062; D=$Q/job
M=$Q/$NAME.done; rm -f "$M"
CHAIN_STATE=$Q/$NAME.state; CHAIN_LOG=$Q/chain.log; CHAIN_SSH=
CHAIN_BOX=blx04; CHAIN_TASK=2062; export FASTH3_BLX04_TASK=2062 FASTH3_BLX04_DUE=${T2062_DUE:-07:15}
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
REASON="the route to yyz2-c21u08 is down (loopback forward refused, 03:09 PST 12-17), the rows of order o1129 are promised for 07:15 PST, and the rows of task 2055 that this task reuses were measured on this box."
export FASTH3_BLX04_REASON="$REASON"
R=0; trap 'echo $R > "$M"' EXIT
AFTER=${T2062_AFTER:-}; n=0
while [ -n "$AFTER" ] && [ ! -e "$AFTER" ]; do
  [ $n -lt ${T2062_AFTER_MIN:-300} ] || { echo "$AFTER is not there after $n min: nothing sent" | tee -a $Q/chain-steps.log; R=75; exit 75; }
  n=$((n + 1)); sleep 60
done
echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') chain $NAME starts (waited $n min): sending $*" | tee -a $Q/chain-steps.log
for step in "$@"; do
  IFS=: read -r L TRIES <<< "$step"
  timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-c21u08 true > /dev/null 2>&1; RT=$?
  echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') route test to yyz2-c21u08 before $L: rc $RT (0 = up; the jobs stay on blx04)" | tee -a $Q/chain-steps.log
  ok=6
  for t in $(seq 1 "$TRIES"); do
    SPEC=$D/job-$L-$t.spec
    printf '%s\n' "ID=erosmax-t2062-$L-$t" TASK=t2062 "CONFIG=erosmax-t2062-$L-$t" TIMEOUT=600 WORKDIR=$Q ENV=$D/env2062.yaml \
      "CMD=bash $D/run2062.sh 570 $L-$t" "# blx04 reason: $REASON" "# blx04 due: $FASTH3_BLX04_DUE" > $SPEC
    chain_job $L.$t $D/blx04-submit.sh $SPEC || true
    echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $L try $t: job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}" | tee -a $Q/chain-steps.log
    ok=${CHAIN_JOB_EXIT:-6}
    ttp progress report result --key "blx04-$L-$t" "t2062 blx04 job ${CHAIN_JOB_ID:-none} ($L try $t) exit $ok, $(grep -c '"row": "clip"' $Q/out/$L/rows.jsonl 2> /dev/null) clip rows in $Q/out/$L/rows.jsonl" > /dev/null 2>&1 || true
    [ "$ok" = 7 ] || break
  done
  [ "$ok" = 0 ] || { [ $R != 0 ] || R=$ok; echo "$L ended with $ok" | tee -a $Q/chain-steps.log; }
done
exit $R
