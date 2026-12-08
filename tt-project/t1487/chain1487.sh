#!/bin/bash
# chain1487.sh <name> <spec>: one spec on the blx04 broker through blx04-submit.sh (600 s, preemptable). A job that
# ends with part of its plan kept (exit 7: preempted, or out of budget) is followed by one more, at most 3 jobs.
# A refused submit (users first, a stream, a window of sulphur's) is tried again every 60 s.
# Launch: ttp detach <name> --idle-ok "waits on the blx04 broker" -- bash chain1487.sh <name> <spec>
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); N=${1:?name}; SPEC=${2:?spec}
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=240; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1
trap 'echo $? > "$M"' EXIT
for t in 1 2 3; do
  chain_job $N.$t $D/blx04-submit.sh "$SPEC" && break || true
  echo "$N.$t: job ${CHAIN_JOB_ID:-none} ${CHAIN_JOB_STATUS:-?} exit ${CHAIN_JOB_EXIT:-?}" >> $D/$N.log
  [ "$CHAIN_JOB_EXIT" = 7 ] || break
done
[ "$CHAIN_JOB_EXIT" = 0 ]
