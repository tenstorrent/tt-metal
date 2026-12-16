#!/bin/bash
# Review task 2017 chain on the project host: bash chain2017.sh <name> r1:<tries>[:<HHMM due>]
# Task 1991's chain1991.sh with the names changed. A step is drive2017.py's job r1 (run2017.sh: cell fl10p4 at seed 42
# with the switch unset, =1 and =0, one model load). It is sent again as r1-<next try>, into the same out/r1 folder,
# while its job ends with 7 (stopped for a user's job or out of time), at most <tries> times.
# Jobs go through the blx04 broker by blx04-submit.sh, one at a time, each ending by itself inside 300 s (task 1991's
# job 150 ran this cell in 105 s behind a 32 s load).
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
NAME=${1:?name}; shift
Q=/home/smarton/fasth3/data/t2017; D=$Q/job
M=$Q/$NAME.done; rm -f "$M"
CHAIN_STATE=$Q/$NAME.state; CHAIN_LOG=$Q/chain.log; CHAIN_SSH=
CHAIN_BOX=blx04; CHAIN_TASK=2017
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
export FASTH3_BLX04_TASK=2017
export FASTH3_BLX04_REASON="the ErosMax weights and the upscaler are staged only on blx04 (the second ErosMax box is not ready yet)"
R=0; trap 'echo $R > "$M"' EXIT
for step in "$@"; do
  IFS=: read -r L TRIES DUE <<< "$step"
  # <job>:<tries>:<HHMM>: the step's promised time for blx04's order among FastH3's waiting chains (fasth3-blx04-last-resort)
  [ -z "$DUE" ] || export FASTH3_BLX04_DUE=${DUE:0:2}:${DUE:2:2}
  ok=6
  for t in $(seq 1 "$TRIES"); do
    SPEC=$D/job-$L-$t.spec
    printf '%s\n' "ID=erosmax-t2017-$L-$t" TASK=t2017 "CONFIG=erosmax-t2017-$L-$t" TIMEOUT=370 WORKDIR=$Q ENV=$D/env2017.yaml \
      "CMD=bash $D/run2017.sh 340 $L-$t" \
      "# blx04 reason: the ErosMax weights and the upscaler are staged only on blx04 (the second ErosMax box is not ready yet)." \
      "# blx04 due: ${FASTH3_BLX04_DUE:-none}" > $SPEC
    chain_job $L.$t $D/blx04-submit.sh $SPEC || true
    echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $L try $t: job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}" | tee -a $Q/chain-steps.log
    ok=${CHAIN_JOB_EXIT:-6}
    [ "$ok" = 7 ] || break
  done
  [ "$ok" = 0 ] || { [ $R != 0 ] || R=$ok; echo "$L ended with $ok" | tee -a $Q/chain-steps.log; }
done
exit $R
