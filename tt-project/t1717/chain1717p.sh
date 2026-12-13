#!/bin/bash
# Task 1717 part B chain (order o675): one job on blx04's broker (spec = $1, default jobb.spec), in the line with the
# other FastH3 chains (a refused submit is tried again a minute later). One try: exit 7 means the plan's tail (seeds
# 43 and 44, "only if they fit") did not fit; the rows it has count. Rerunning it adopts a recorded job (chainlib).
# Launch: ttp detach pad1717 --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/data/t1717/job/chain1717p.sh [spec] [step]
set -o pipefail
D=/home/smarton/fasth3/data/t1717/job; Q=/home/smarton/fasth3/data/t1717; SPEC=${1:-$D/jobb.spec}; STEP=${2:-pb1}
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$Q/chain-$STEP.done; rm -f "$M"; CHAIN_STATE=$Q/chain.state; CHAIN_LOG=$Q/chain.log; CHAIN_SSH=
CHAIN_BOX=blx04; CHAIN_TASK=1717
CHAIN_SUBMIT_WAIT=60; CHAIN_SUBMIT_TRIES=150
trap 'echo $? > "$M"' EXIT
chain_job $STEP.1 $D/blx04-submit.sh $SPEC || true
echo "job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}"
O=$(readlink -f $Q/out/lastpad)
[ -s "$O/rows.md" ] && cp $O/rows.md $Q/rows-$STEP.md
[ "${CHAIN_JOB_EXIT:-1}" = 0 ] || [ "${CHAIN_JOB_EXIT:-1}" = 7 ]
