#!/bin/bash
# Task #1392 part B: the first blx04 broker job of arm AU (the Mystic author's setup; unit au). From t1386/chain1386c.sh
# (tt-project/harness/templates/chain/example-chain.sh). One job; a second is submitted only as the same plan's resume
# after a signal (a preempt): run1392.sh skips kept clips. A job stopped by its own clock is not submitted again here:
# RULE-AUTHOR's end condition is checked after the first job. usage: chain1392b.sh   reads spec-au.txt, writes au.state, au.log, au.done
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
source "${CHAINLIB:-/home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh}"
N=au; M=$D/$N.done; rm -f "$M"; O=/home/smarton/fasth3/data/t1392/out/$N
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1
SUB="bash $D/blx04-submit.sh"
trap 'echo $? > "$M"' EXIT
for k in 1 2; do
  chain_job $N.$k $SUB "$D/spec-$N.txt" < /dev/null || true
  [ "$CHAIN_JOB_EXIT" = 7 ] || break
  grep -q '^signal:' $O/stopped 2>/dev/null || tail -3 $O/run.last.log 2>/dev/null | grep -q 'rc 143' || break
done
[ "$CHAIN_JOB_EXIT" = 0 ]
