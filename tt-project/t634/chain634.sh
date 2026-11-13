#!/bin/bash
# t634 chain on blx04: stage, then one broker job at a time (unit, e23on, e23off, e25on, e25off), then the CPU compare.
# Launch: ttp detach chain634 --  (round 2, after the 1800 s resize: env CHAIN_ROUND=r2 CHAIN_MODES="e23on e23off e25on e25off" bash ...)
# Launch was: bash /home/smarton/fasth3/tt-metal/tt-project/t634/chain634.sh  (relaunch unchanged after a reboot)
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t634
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/chain634.done; rm -f "$M"
CHAIN_STATE=${CHAIN_STATE:-$D/chain634.state}; CHAIN_LOG=$D/chain634.log; CHAIN_SSH=
SUB=$D/blx04-submit.sh
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
mkdir -p $R/tmp
[ -e $R/T634_COMMIT ] || git -C /home/smarton/fasth3/tt-metal/tt-project/worktrees/t634 rev-parse HEAD > $R/T634_COMMIT
[ -d $R/jit ] || { ionice -c3 cp -a /home/smarton/fasth3/data/t511/jit $R/jit.tmp && mv $R/jit.tmp $R/jit; }
echo "stage done commit=$(cat $R/T634_COMMIT)" >> $CHAIN_LOG
for m in ${CHAIN_MODES:-unit e23on e23off e25on e25off}; do
  ok=0
  for t in 1 2 3; do  # e2e: a contention stop after 600 s still leaves the JIT and weight caches warmer for the next try
    if chain_job ${CHAIN_ROUND:+$CHAIN_ROUND.}$m.$t $SUB "$D/spec-$m.txt"; then ok=1; break; fi
  done
  echo "$m ok=$ok job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT" >> $D/chain634.results
  k=failure; [ $ok = 1 ] && k=result
  ttp progress report $k --key t634-$m "$m ok=$ok job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT" || true
  [ $ok = 1 ] || FAIL=$((FAIL + 1))
done
/home/smarton/fasth3/tt-metal/python_env/bin/python $D/compare634.py $R > $D/compare634.txt 2>&1 || FAIL=$((FAIL + 1))
exit 0
