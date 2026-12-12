#!/bin/bash
# Task 1717 chain: one job on blx04's broker (spec = $1, default job1.spec), a second try only when the first ended
# resumable (exit 7: a cold first job ran out of time). Rerunning it adopts a recorded job (chainlib).
# Launch: ttp detach chain1717 --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/data/t1717/job/chain1717.sh [spec] [step]
set -o pipefail
D=/home/smarton/fasth3/data/t1717/job; Q=/home/smarton/fasth3/data/t1717; SPEC=${1:-$D/job1.spec}; STEP=${2:-j1}
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$Q/chain-$STEP.done; rm -f "$M"; CHAIN_STATE=$Q/chain.state; CHAIN_LOG=$Q/chain.log; CHAIN_SSH=
CHAIN_BOX=blx04; CHAIN_TASK=1717
CHAIN_SUBMIT_WAIT=60; CHAIN_SUBMIT_TRIES=150  # a refused submit (another FastH3 job is on blx04) is tried again a minute later
trap 'echo $? > "$M"' EXIT
for t in 1 2; do
  chain_job $STEP.$t $D/blx04-submit.sh $SPEC || true
  echo "try $t: job exit ${CHAIN_JOB_EXIT:-none}"
  [ "${CHAIN_JOB_EXIT:-}" = 7 ] || break
done
O=$(readlink -f $Q/out/last)
[ -s "$O/rows.md" ] && cp $O/rows.md $Q/rows-$STEP.md
[ "${CHAIN_JOB_EXIT:-1}" = 0 ]
