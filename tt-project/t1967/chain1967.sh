#!/bin/bash
# Task 1967: sends the one blx04 broker job and sends it again while it ends with 7 (preempted or cut by its budget).
#   chain1967.sh <name> <label> [tries]      From task 1957's chain1957.sh.
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
NAME=${1:?name}; L=${2:?label}; TRIES=${3:-3}
Q=/home/smarton/fasth3/data/t1967; D=$Q/job
M=$Q/$NAME.done; rm -f "$M"
CHAIN_STATE=$Q/$NAME.state; CHAIN_LOG=$Q/chain.log; CHAIN_SSH=
CHAIN_BOX=blx04; CHAIN_TASK=1967
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
REASON="ErosMax fast weights and a build of the ltx-rt tip are on blx04 only; FastH3's ErosMax staging on yyz2-c21u08 was removed on 12-16 and none goes there again without a new order (message id 6345)."
R=6; trap 'echo $R > "$M"' EXIT
for t in $(seq 1 "$TRIES"); do
  SPEC=$D/job-$L-$t.spec
  printf '%s\n' "ID=t1967-$L-$t" TASK=t1967 "CONFIG=t1967-$L-$t" TIMEOUT=600 WORKDIR=$Q ENV=$D/env1967.yaml \
    "CMD=bash $D/run1967.sh 570 $L run" "# blx04 reason: $REASON" > $SPEC
  chain_job $L.$t $D/blx04-submit.sh $SPEC || true
  echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $L try $t: job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}" | tee -a $Q/chain-steps.log
  R=${CHAIN_JOB_EXIT:-6}
  [ "$R" = 7 ] || break
done
exit $R
