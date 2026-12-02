#!/bin/bash
# chain1166.sh <key>: task #1166's blx04 job of spec-<key>.txt through chainlib (the job id is kept in <key>.state, so
# a relaunch adopts the job). A refused submit (exit 75: the 12:10 PST broker-fix hold until 14:00 PST, a full FastH3
# queue, a live stream) is retried by chainlib; a job stopped by the clock or a preempt (exit 7) is run once more.
# Launch: ttp detach chain1166-<key> --idle-ok "waits on the blx04 broker" -- bash <this file> <key>
set -eo pipefail
K=${1:?key}
D=$(cd "$(dirname "$0")" && pwd)
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/$K.done; rm -f "$M"
CHAIN_STATE=$D/$K.state; CHAIN_LOG=$D/$K.log; CHAIN_SSH=; CHAIN_PLAN=1
CHAIN_SUBMIT_TRIES=120; CHAIN_SUBMIT_WAIT=180  # 6 h of refusals at most
trap 'echo $? > "$M"' EXIT
for t in 1 2; do
  chain_job $K.$t $D/blx04-submit.sh "$D/spec-$K.txt" && break || true
  [ "$CHAIN_JOB_EXIT" = 7 ] || break
done
[ "$CHAIN_JOB_EXIT" = 0 ]
