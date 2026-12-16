#!/bin/bash
# Task 1957: sends the one blx04 broker job and sends it again while it ends with 7 (preempted or cut by its budget).
#   chain1957.sh <name> <label> [tries] [procs]      From task 1949's chain1949.sh.
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
NAME=${1:?name}; L=${2:?label}; TRIES=${3:-3}; PROCS=${4:-voice,lx}
Q=/home/smarton/fasth3/data/t1957; D=$Q/job
M=$Q/$NAME.done; rm -f "$M"
CHAIN_STATE=$Q/$NAME.state; CHAIN_LOG=$Q/chain.log; CHAIN_SSH=
CHAIN_BOX=blx04; CHAIN_TASK=1957
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
REASON="the ErosMax staging on yyz2-c21u08 was removed (message id 6511)"
R=6; trap 'echo $R > "$M"' EXIT
for t in $(seq 1 "$TRIES"); do
  SPEC=$D/job-$L-$t.spec
  printf '%s\n' "ID=t1957-$L-$t" TASK=t1957 "CONFIG=t1957-$L-$t" TIMEOUT=600 WORKDIR=$Q ENV=$D/env1957.yaml \
    "CMD=bash $D/run1957.sh 570 $L $PROCS" "# blx04 reason: $REASON" > $SPEC
  chain_job $L.$t $D/blx04-submit.sh $SPEC || true
  echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $L try $t: job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}" | tee -a $Q/chain-steps.log
  R=${CHAIN_JOB_EXIT:-6}
  [ "$R" = 7 ] || break
done
exit $R
