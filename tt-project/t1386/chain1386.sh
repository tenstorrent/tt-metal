#!/bin/bash
# Task #1386: one blx04 broker job per unit (lxtext = step 1b: the text-only prompt on Mystic 0.25 on the full ErosMax
# file with the LightX2V adapter, 4 small + 3 full). From tt-project/harness/templates/chain/example-chain.sh.
# A job stopped by the clock or a preempt (exit 7) is submitted again under a new key: run1386.sh skips kept clips.
# usage: chain1386.sh [<unit>]   reads spec-<unit>.txt, writes <unit>.state, <unit>.log, <unit>.done
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
source "${CHAINLIB:-/home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh}"
N=${1:-lxtext}; M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1
SUB="bash $D/blx04-submit.sh"
trap 'echo $? > "$M"' EXIT
for k in 1 2 3; do
  chain_job $N.$k $SUB "$D/spec-$N.txt" < /dev/null || true
  [ "$CHAIN_JOB_EXIT" = 7 ] || break
done
[ "$CHAIN_JOB_EXIT" = 0 ]
