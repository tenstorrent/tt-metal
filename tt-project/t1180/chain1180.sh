#!/bin/bash
# chain1180.sh <name>: one blx04 job of task #1180 (spec-<name>.txt), resubmitted once only if it stopped resumable
# (exit 7). Launch: ttp detach chain1180-<name> --idle-ok "waits on the blx04 broker" -- bash <this file> <name>
# <name>.done holds the chain's exit code once it is over (a relaunch overwrites it).
set -eo pipefail
N=${1:?name}
D=/home/smarton/fasth3/tt-metal/tt-project/t1180
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_PLAN=1
trap 'echo $? > /home/smarton/fasth3/tt-metal/tt-project/t1180/'"$N"'.done' EXIT
for t in 1 2; do
  chain_job $N.$t $D/blx04-submit.sh "$D/spec-$N.txt" && break || true
  [ "$CHAIN_JOB_EXIT" = 7 ] || break
done
[ "$CHAIN_JOB_EXIT" = 0 ]
