#!/bin/bash
# t648 chain on blx04: stage, then one broker job at a time, then the CPU compare.
# Relaunch unchanged after a reboot: chainlib adopts jobs already submitted. CHAIN_MODES picks units (<cell>-<arm>).
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t648
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/chain648.done; rm -f "$M"
CHAIN_STATE=${CHAIN_STATE:-$D/chain648.state}; CHAIN_LOG=$D/chain648.log; CHAIN_SSH=
SUB=$D/blx04-submit.sh
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
mkdir -p $R/tmp
# Gate: the release build (detached run 2528) and the host-only tests pass before any device job.
B=/home/smarton/fasth3/tt-metal/tt-project/state/runs/2528/build648.rc
while [ ! -s $B ]; do sleep 60; done
[ "$(cat $B)" = 0 ] || { echo "build rc $(cat $B)" >> $CHAIN_LOG; FAIL=1; exit 0; }
if ! $D/cpu648.sh > $D/cpu648.log 2>&1; then echo "cpu tests failed: $(tail -1 $D/cpu648.log)" >> $CHAIN_LOG; FAIL=1; exit 0; fi
echo "cpu tests: $(tail -1 $D/cpu648.log)" >> $CHAIN_LOG
git -C /home/smarton/fasth3/tt-metal/tt-project/worktrees/t648 rev-parse HEAD > $R/T648_COMMIT
[ -d $R/jit ] || { cp -al /home/smarton/fasth3/data/t636/jit $R/jit.tmp && mv $R/jit.tmp $R/jit; }
[ -e $R/kf.png ] || cp /home/smarton/fasth3/data/t636/kf.png $R/kf.png
echo "stage done commit=$(cat $R/T648_COMMIT)" >> $CHAIN_LOG
for m in ${CHAIN_MODES:-repro-on turbo-on turbo-off eros-on eros-off}; do
  ok=0; out=$R/out_${m/-/_}
  for t in 1 2 3; do
    if chain_job ${CHAIN_ROUND:+$CHAIN_ROUND.}$m.$t $SUB "$D/spec-$m.txt"; then ok=1; break; fi
    # a deterministic failure (not a contention stop) is not retried
    if grep -qE "Traceback|TT_FATAL|TT_THROW|FAILED|AssertionError" $out/run.log 2>/dev/null && ! grep -q "Timeout" $out/run.log; then break; fi
  done
  echo "$m ok=$ok job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT" >> $D/chain648.results
  k=failure; [ $ok = 1 ] && k=result
  ttp progress report $k --key t648-$m "$m ok=$ok job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT" || true
  [ $ok = 1 ] || FAIL=$((FAIL + 1))
done
/home/smarton/fasth3/tt-metal/python_env/bin/python $D/compare648.py $R > $D/compare648.txt 2>&1 || FAIL=$((FAIL + 1))
exit 0
