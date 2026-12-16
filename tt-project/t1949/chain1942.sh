#!/bin/bash
# Task 1942 chain on the project host:
#   bash chain1942.sh <name> <label>:<plain arms or ->:<voice arms or ->:<tries>[:<voice file>[:<run1942.sh's 5th argument>]] ...
# A step is a label folder; it is sent again (the driver goes on after its saved clips) while its job ends with 7
# (stopped or out of time), at most <tries> times. Jobs go through the blx04 broker by blx04-submit.sh, one at a
# time, each ending by itself inside 600 s.
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
NAME=${1:?name}; shift
Q=/home/smarton/fasth3/data/t1942; D=$Q/job
M=$Q/$NAME.done; rm -f "$M"
CHAIN_STATE=$Q/$NAME.state; CHAIN_LOG=$Q/chain.log; CHAIN_SSH=
CHAIN_BOX=blx04; CHAIN_TASK=1942
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
R=0; trap 'echo $R > "$M"' EXIT
# T1942_HEAD_START=<s>: wait this long before the first job, so that another FastH3 task that waited for the box too
# (task 1946, which goes first: coordinator update 22:17 PST 12-15) has its job in the broker before this one asks
sleep "${T1942_HEAD_START:-0}"
for step in "$@"; do
  IFS=: read -r L PARMS VARMS TRIES VF MODE <<< "$step"
  ok=6
  for t in $(seq 1 "$TRIES"); do
    SPEC=$D/job-$L-$t.spec
    printf '%s\n' "ID=momo-t1942-$L-$t" TASK=t1942 "CONFIG=momo-t1942-$L-$t" TIMEOUT=600 WORKDIR=$Q ENV=$D/env1942.yaml \
      "CMD=bash $D/run1942.sh 570 $L $PARMS $VARMS ${MODE:--} $VF" \
      "# blx04 reason: the ErosMax weights and a built tree are on blx04, and the timing rows must compare with jobs 947, 951 and 956 taken there on build 91b739f8f40b (task 1942)" > $SPEC
    chain_job $L.$t $D/blx04-submit.sh $SPEC || true
    echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $L try $t: job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}" | tee -a $Q/chain-steps.log
    ok=${CHAIN_JOB_EXIT:-6}
    [ "$ok" = 7 ] || break
  done
  [ "$ok" = 0 ] || { [ $R != 0 ] || R=$ok; echo "$L ended with $ok" | tee -a $Q/chain-steps.log; }
done
exit $R
