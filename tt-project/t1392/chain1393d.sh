#!/bin/bash
# Task #1393 part D: the one blx04 job of arm l75 (blx04 job 175's full-file recipe with the LightX2V adapter at 0.75;
# rule file /home/smarton/fasth3/private/blur-textonly/mystic-fullfile/RULE-L75.txt, written before any submit).
# One job. A second submit only resumes a job a signal stopped (a broker preempt): kept clips and the leaf are reused.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
source "${CHAINLIB:-/home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh}"
N=l75; M=$D/$N.done; rm -f "$M"; O=/home/smarton/fasth3/data/t1392/out/v1nm025l75
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1
SUB="bash $D/blx04-submit.sh"
trap 'echo $? > "$M"' EXIT
[ -e /home/smarton/fasth3/data/t1392/premerged-l75/index.json ]
for k in 1 2; do
  chain_job $N.$k $SUB "$D/spec-$N.txt" < /dev/null || true
  [ "$CHAIN_JOB_EXIT" = 7 ] || break
  grep -q '^signal:' $O/stopped 2>/dev/null || tail -3 $O/run.last.log 2>/dev/null | grep -q 'rc 143' || break
done
[ "$CHAIN_JOB_EXIT" = 0 ]
