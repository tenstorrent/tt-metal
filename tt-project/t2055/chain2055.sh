#!/bin/bash
# Task 2055 chain on the project host: bash chain2055.sh <name> <job>:<tries>[:<HHMM due>] ...
# A step is one job of drive2055.py (j1..j12; run2055.sh, both sides of every pair in the job). It is sent again as
# <job>-<next try>, into the same out/<job> folder (the cells that ended are skipped), while its job ends with 7
# (stopped for a user's job or out of time), at most <tries> times.
# Jobs go through the blx04 broker by blx04-submit.sh, one at a time, each ending by itself inside 600 s.
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
NAME=${1:?name}; shift
Q=/home/smarton/fasth3/data/t2055; D=$Q/job
M=$Q/$NAME.done; rm -f "$M"
CHAIN_STATE=$Q/$NAME.state; CHAIN_LOG=$Q/chain.log; CHAIN_SSH=
CHAIN_BOX=blx04; CHAIN_TASK=2055; export FASTH3_BLX04_TASK=2055
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
R=0; trap 'echo $R > "$M"' EXIT
for step in "$@"; do
  IFS=: read -r L TRIES DUE <<< "$step"
  # <job>:<tries>:<HHMM>: the step's promised time for blx04's order among FastH3's waiting chains (fasth3-blx04-last-resort)
  [ -z "$DUE" ] || export FASTH3_BLX04_DUE=${DUE:0:2}:${DUE:2:2}
  ok=6
  for t in $(seq 1 "$TRIES"); do
    SPEC=$D/job-$L-$t.spec
    printf '%s\n' "ID=erosmax-t2055-$L-$t" TASK=t2055 "CONFIG=erosmax-t2055-$L-$t" TIMEOUT=600 WORKDIR=$Q ENV=$D/env2055.yaml \
      "CMD=bash $D/${RUN2055:-run2055.sh} 570 $L-$t" \
      "# blx04 reason: message id 7046 names blx04 (Run it when blx04 or another box is free); yyz2-c21u08 carries two other FastH3 device tasks at its label cap and another project reported a chip fault there at about 21:58 PST 12-16." > $SPEC
    chain_job $L.$t $D/blx04-submit.sh $SPEC || true
    echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $L try $t: job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}" | tee -a $Q/chain-steps.log
    ok=${CHAIN_JOB_EXIT:-6}
    [ "$ok" = 7 ] || break
  done
  [ "$ok" = 0 ] || { [ $R != 0 ] || R=$ok; echo "$L ended with $ok" | tee -a $Q/chain-steps.log; }
done
exit $R
