#!/bin/bash
# Task 2075: the decoder-only jobs on blx04, one at a time through the broker (chain_job: a relaunch adopts a job).
# dec1 up to 3 sends (a job that ran out of time resumes at its next arm), then float1 up to 2.
set -eo pipefail
D=/home/smarton/fasth3/data/t2075/kit
source "${CHAINLIB:-/home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh}"
M=$D/chain2075.done; rm -f "$M"
CHAIN_STATE=$D/chain2075.state; CHAIN_LOG=$D/chain2075.log
CHAIN_SSH=
CHAIN_BOX=blx04 CHAIN_TASK=2075 CHAIN_SUBMIT_WAIT=90 CHAIN_SUBMIT_TRIES=60
SUB=$D/blx04-submit.sh
trap 'echo $? > "$M"' EXIT
for t in 1 2 3; do
  chain_job dec1.$t $SUB $D/job-dec1-$t.spec && break || true
  [ "$CHAIN_JOB_EXIT" = 7 ] || break
done
echo "dec1 exit ${CHAIN_JOB_EXIT:-none}" > $D/chain2075.dec1
for t in 1 2; do
  chain_job float1.$t $SUB $D/job-float1-$t.spec && break || true
  [ "$CHAIN_JOB_EXIT" = 7 ] || break
done
echo "float1 exit ${CHAIN_JOB_EXIT:-none}" > $D/chain2075.float1
