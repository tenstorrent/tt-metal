#!/bin/bash
# chain1165.sh: task #1165's one blx04 job (spec-r.txt), resubmitted once only if it stopped resumable (exit 7).
# Launch: ttp detach chain1165 --idle-ok "waits on the blx04 broker" -- bash <this file>
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/r.done; rm -f "$M"
CHAIN_STATE=$D/r.state; CHAIN_LOG=$D/r.log; CHAIN_SSH=; CHAIN_PLAN=1
trap 'echo $? > "$M"' EXIT
for t in 1 2; do
  chain_job r.$t $D/blx04-submit.sh "$D/spec-r.txt" && break || true
  [ "$CHAIN_JOB_EXIT" = 7 ] || break
done
[ "$CHAIN_JOB_EXIT" = 0 ]
