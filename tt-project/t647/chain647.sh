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
# Weight cache for the e2e cell: a hardlinked copy of #648's turbo cache (cache files are written once, by rename).
[ -d $R/dit_cache/turbo ] || { mkdir -p $R/dit_cache && cp -al /home/smarton/fasth3/data/t648/dit_cache/turbo $R/dit_cache/turbo.tmp && mv $R/dit_cache/turbo.tmp $R/dit_cache/turbo; }
# Kernels #648's jobs compiled (same kernel-hash layout), added where ours lack them.
K=tt-metal-cache8180754491656336024/kernels
[ -d /home/smarton/fasth3/data/t648/jit/$K ] && cp -alrn /home/smarton/fasth3/data/t648/jit/$K/. $R/jit/$K/ || true
echo "stage done commit=$(cat $R/T647_COMMIT)" >> $CHAIN_LOG
for m in ${CHAIN_MODES:-repro e2e}; do
  ok=0
  for t in 1 2 3; do
    if chain_job ${CHAIN_ROUND:+$CHAIN_ROUND.}$m.$t $SUB "$D/spec-$m.txt"; then ok=1; fi
    # Safety (coordinator 2026-11-13): after each job of ours, wait for the broker's post-job health gate; a chip off
    # the bus, a failed reset or a power-cycle stops all device work of this chain, with no retry.
    if [ -n "${CHAIN_JOB_ID:-}" ]; then
      sleep 420  # job 649: chip loss logged 3m14s after the job ended
      jl=$(ls /var/log/tt-device-broker/*_${CHAIN_JOB_ID}.log 2>/dev/null | tail -1)
      if [ -n "$jl" ] && grep -qE "fell off the PCIe bus|did NOT come back|power.cycle|did NOT verify healthy" "$jl"; then
        echo "$m: STOP after job $CHAIN_JOB_ID: device fault in its post-job gate ($jl)" | tee -a $CHAIN_LOG
        ttp progress report failure --key t647-device-fault "job $CHAIN_JOB_ID: device fault after our job; chain stopped" || true
        FAIL=$((FAIL + 100)); ok=0; break 2
      fi
    fi
    [ $ok = 1 ] && break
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
