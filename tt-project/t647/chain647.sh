#!/bin/bash
# t647 chain on blx04: stage, then one broker job at a time (repro, e2e), then the CPU compare.
# Relaunch unchanged after a reboot: chainlib adopts jobs already submitted.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t647
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/chain647.done; rm -f "$M"
CHAIN_STATE=${CHAIN_STATE:-$D/chain647.state}; CHAIN_LOG=$D/chain647.log; CHAIN_SSH=
SUB=$D/blx04-submit.sh
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
mkdir -p $R/tmp
git -C /home/smarton/fasth3/tt-metal/tt-project/worktrees/t647 rev-parse HEAD > $R/T647_COMMIT
[ -d $R/jit ] || { cp -al /home/smarton/fasth3/data/t636/jit $R/jit.tmp && mv $R/jit.tmp $R/jit; }
[ -e $R/kf.png ] || cp /home/smarton/fasth3/data/t636/kf.png $R/kf.png
echo "stage done commit=$(cat $R/T647_COMMIT)" >> $CHAIN_LOG
for m in ${CHAIN_MODES:-repro e2e}; do
  ok=0
  for t in 1 2 3; do
    if chain_job ${CHAIN_ROUND:+$CHAIN_ROUND.}$m.$t $SUB "$D/spec-$m.txt"; then ok=1; break; fi
    # a deterministic failure (not a contention stop) is not retried
    if grep -qE "Traceback|TT_FATAL|TT_THROW|FAILED|AssertionError" $R/out_$m/run.log 2>/dev/null && ! grep -q "Timeout" $R/out_$m/run.log; then break; fi
  done
  echo "$m ok=$ok job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT" >> $D/chain647.results
  k=failure; [ $ok = 1 ] && k=result
  ttp progress report $k --key t647-$m "$m ok=$ok job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT" || true
  [ $ok = 1 ] || FAIL=$((FAIL + 1))
done
/home/smarton/fasth3/tt-metal/python_env/bin/python $D/compare647.py $R > $D/compare647.txt 2>&1 || FAIL=$((FAIL + 1))
exit 0
