#!/bin/bash
# Task #1392 step 1c (in task #1386's folder): the ONE blx04 broker job of unit mys1c (seed 44's wall-sign swap on
# served Mystic text-only). From chain1386.sh (tt-project/harness/templates/chain/example-chain.sh).
# End condition of the order: one job. A second job is submitted only as the same plan's resume after a signal
# (a preempt): run1386c.sh skips kept clips. A job stopped by its own clock is not submitted again.
# usage: chain1386c.sh   reads spec-mys1c.txt, writes mys1c.state, mys1c.log, mys1c.done
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
source "${CHAINLIB:-/home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh}"
N=mys1c; M=$D/$N.done; rm -f "$M"; O=/home/smarton/fasth3/data/t1386/out/$N
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1
SUB="bash $D/blx04-submit.sh"
trap 'echo $? > "$M"' EXIT
for k in 1 2; do
  chain_job $N.$k $SUB "$D/spec-$N.txt" < /dev/null || true
  [ "$CHAIN_JOB_EXIT" = 7 ] || break
  grep -q '^signal:' $O/stopped 2>/dev/null || tail -3 $O/run.last.log 2>/dev/null | grep -q 'rc 143' || break
done
[ "$CHAIN_JOB_EXIT" = 0 ]
