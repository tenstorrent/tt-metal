#!/bin/bash
# Task 1983 chain on the project host: bash chain1983.sh <name> j1:<tries>
# One job of drive1983.py (run1983.sh): the web default cell three ways, the key unset / =1 / =0, seed 42. Sent again as
# j1-<next try> into the same out/j1 folder while its job ends with 7 (stopped for a user's job or out of time).
# Jobs go through the blx04 broker by blx04-submit.sh, one at a time, each ending by itself inside 590 s.
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
NAME=${1:?name}; shift
Q=/home/smarton/fasth3/data/t1983; D=$Q/job
M=$Q/$NAME.done; rm -f "$M"
CHAIN_STATE=$Q/$NAME.state; CHAIN_LOG=$Q/chain.log; CHAIN_SSH=
CHAIN_BOX=blx04; CHAIN_TASK=1983
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
export FASTH3_BLX04_DUE=10:40
R=0; trap 'echo $R > "$M"' EXIT
for step in "$@"; do
  IFS=: read -r L TRIES <<< "$step"
  ok=6
  for t in $(seq 1 "$TRIES"); do
    SPEC=$D/job-$L-$t.spec
    printf '%s\n' "ID=erosmax-t1983-$L-$t" TASK=t1983 "CONFIG=erosmax-t1983-$L-$t" TIMEOUT=590 WORKDIR=$Q ENV=$D/env1983.yaml \
      "CMD=bash $D/run1983.sh 560 $L-$t" \
      "# blx04 reason: the ErosMax weights and the fl10 pictures, noise and driver of task 1971 are staged only on blx04 (no ErosMax staging on the broker box without a new order)." \
      "# blx04 due: 10:40" > $SPEC
    chain_job $L.$t $D/blx04-submit.sh $SPEC || true
    echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $L try $t: job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}" | tee -a $Q/chain-steps.log
    ok=${CHAIN_JOB_EXIT:-6}
    [ "$ok" = 7 ] || break
  done
  [ "$ok" = 0 ] || { [ $R != 0 ] || R=$ok; echo "$L ended with $ok" | tee -a $Q/chain-steps.log; }
done
exit $R
