#!/bin/bash
# t645 chain on blx04: stage, then one broker job at a time (unit, e25s, e25soff, e23s, e25g), then the CPU compare.
# Relaunch unchanged after a reboot: chainlib adopts jobs already submitted.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t645
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/chain645.done; rm -f "$M"
CHAIN_STATE=${CHAIN_STATE:-$D/chain645.state}; CHAIN_LOG=$D/chain645.log; CHAIN_SSH=
SUB=$D/blx04-submit.sh
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
mkdir -p $R/tmp
git -C /home/smarton/fasth3/tt-metal/tt-project/worktrees/t645 rev-parse HEAD > $R/T645_COMMIT
[ -d $R/jit ] || { cp -al /home/smarton/fasth3/data/t634/jit $R/jit.tmp && mv $R/jit.tmp $R/jit; }
echo "stage done commit=$(cat $R/T645_COMMIT)" >> $CHAIN_LOG
for m in ${CHAIN_MODES:-unit e25s e25soff e23s e25g}; do
  ok=0
  for t in 1 2 3; do
    if chain_job ${CHAIN_ROUND:+$CHAIN_ROUND.}$m.$t $SUB "$D/spec-$m.txt"; then ok=1; break; fi
    # a deterministic failure (not a contention stop) is not retried
    if grep -qE "Traceback|TT_FATAL|TT_THROW|FAILED|AssertionError" $R/out_$m/run.log 2>/dev/null && ! grep -q "Timeout" $R/out_$m/run.log; then break; fi
  done
  echo "$m ok=$ok job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT" >> $D/chain645.results
  k=failure; [ $ok = 1 ] && k=result
  ttp progress report $k --key t645-$m "$m ok=$ok job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT" || true
  [ $ok = 1 ] || FAIL=$((FAIL + 1))
  # the unit cell gates the e2e runs: a broken fallback is not worth 4 e2e jobs
  [ "$m" = unit ] && [ $ok != 1 ] && break
done
/home/smarton/fasth3/tt-metal/python_env/bin/python $D/compare645.py $R > $D/compare645.txt 2>&1 || FAIL=$((FAIL + 1))
exit 0
