#!/bin/bash
# chain1214.sh <key>: the per-forward check of task #1214 as blx04 broker jobs, one at a time, behind the box's line.
# spec-<key>.txt is one job (600 s, preemptable). Exit 7 of a job (stopped by the clock or a preempt, what is kept
# stays) gets one more job: 2 jobs at most (the task's device plan). Job ids are kept in <key>.state, so a relaunch
# adopts a running job instead of submitting a duplicate. <key>.done holds the chain's exit code when it ends.
# Launch: ttp detach chain1214-<key> --idle-ok "waits on the blx04 broker" -- bash chain1214.sh <key>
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
