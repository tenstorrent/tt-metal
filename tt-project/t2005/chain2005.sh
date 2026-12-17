#!/bin/bash
# Task 2005 chain on the project host: bash chain2005.sh <name> <label>:<tries>:<prime|prof>[:<fifo MiB>][:<HHMM due>] ...
# A step is one job of run2005.sh (drive2005.py: the decode-only op profile). Sent again as <label>-<next try> while it ends
# with 7 (prime only: out of time inside a cold compile), at most <tries> times. A failed step stops the chain.
# Jobs go through the blx04 broker by blx04-submit.sh, one at a time, each ending by itself inside 600 s.
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
NAME=${1:?name}; shift
Q=/home/smarton/fasth3/data/t2005; D=$Q/job
M=$Q/$NAME.done; rm -f "$M"
CHAIN_STATE=$Q/$NAME.state; CHAIN_LOG=$Q/chain.log; CHAIN_SSH=
CHAIN_BOX=blx04; CHAIN_TASK=2005
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=240
R=0; trap 'echo $R > "$M"' EXIT
for step in "$@"; do
  IFS=: read -r L TRIES MODE FIFO DUE <<< "$step"
  case "$FIFO" in ????) DUE=$FIFO; FIFO= ;; esac
  [ -z "$DUE" ] || export FASTH3_BLX04_DUE=${DUE:0:2}:${DUE:2:2}
  ok=6
  for t in $(seq 1 "$TRIES"); do
    SPEC=$D/job-$L-$t.spec
    printf '%s\n' "ID=erosmax-t2005-$L-$t" TASK=t2005 "CONFIG=erosmax-t2005-$L-$t" TIMEOUT=600 WORKDIR=$Q ENV=$D/env1995.yaml \
      "CMD=bash $D/run2005.sh 570 $L-$t $MODE ${FIFO:-32} ${T2005_CELLS:-es10,fl10}" \
      "# blx04 reason: task 1995's kit and tree build are on blx04, and the profile needs the same box as job 158's rows." > $SPEC
    chain_job $L.$t $D/blx04-submit.sh $SPEC || true
    echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $L try $t: job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}" | tee -a $Q/chain-steps.log
    ok=${CHAIN_JOB_EXIT:-6}
    [ "$ok" = 7 ] || break
  done
  [ "$ok" = 0 ] || { R=$ok; echo "$L ended with $ok" | tee -a $Q/chain-steps.log; break; }
done
exit $R
