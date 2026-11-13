#!/bin/bash
# t650 chain on blx04: one broker job at a time for each cell in CHAIN_CELLS ("mode:tree[:cell]" items), then the CPU compare.
# Relaunch unchanged after a reboot: chainlib adopts jobs already submitted (set CHAIN_ROUND for a new round of the same cells).
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t650; P=/home/smarton/fasth3/tt-metal/tt-project
source $P/harness/templates/chain/chainlib.sh
M=$D/chain650${CHAIN_ROUND:+.$CHAIN_ROUND}.done; rm -f "$M"
CHAIN_STATE=${CHAIN_STATE:-$D/chain650.state}; CHAIN_LOG=$D/chain650.log; CHAIN_SSH=
SUB=$D/blx04-submit.sh
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
mkdir -p $R/tmp
[ -d $R/jit ] || { cp -al /home/smarton/fasth3/data/t645/jit $R/jit.tmp && mv $R/jit.tmp $R/jit; }
for item in ${CHAIN_CELLS:?cells}; do
  IFS=: read -r mode tree cell <<< "$item"; cell=${cell:-$mode-$tree}
  git -C $P/worktrees/$tree rev-parse HEAD > $R/COMMIT_$tree
  echo "stage $cell tree=$tree commit=$(cat $R/COMMIT_$tree)" >> $CHAIN_LOG
  spec=$D/spec-$cell.txt
  cat > $spec <<SPEC
ID=t650-$cell
TASK=t650
CONFIG=t650-$cell
TIMEOUT=1400
WORKDIR=$R
ENV=$P/t634/env634.yaml
CMD=bash $D/run650.sh $mode $tree $cell
NEEDS=$R/jit,/home/smarton/fasth3/data/ltx25/diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors,/home/smarton/fasth3/data/ltx25/vae/ltx-2.5-video-vae-conv-bf16.safetensors
SPEC
  ok=0
  for t in 1 2 3; do
    if chain_job ${CHAIN_ROUND:+$CHAIN_ROUND.}$cell.$t $SUB "$spec"; then ok=1; break; fi
    # safety (coordinator 14:40 PST): a device fault after one of our jobs (chip off the bus, failed reset, power-cycle) stops all device work, no retry
    if [ -n "$CHAIN_JOB_ID" ] && cat "$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)" 2>/dev/null | grep -qiE "fell off the|did NOT come back|power.cycle|did not close the device"; then echo "device fault after job $CHAIN_JOB_ID: stopping, no retry" >> $CHAIN_LOG; FAIL=$((FAIL + 1)); echo "$cell ok=0 job=$CHAIN_JOB_ID device-fault-stop" >> $D/chain650.results; exit 9; fi
    # a deterministic failure (not a contention stop) is not retried
    if grep -qE "Traceback|TT_FATAL|TT_THROW|FAILED|AssertionError" $R/out_$cell/run.log 2>/dev/null && ! grep -q "Timeout" $R/out_$cell/run.log; then break; fi
  done
  echo "$cell ok=$ok job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT" >> $D/chain650.results
  k=failure; [ $ok = 1 ] && k=result
  ttp progress report $k --key t650-$cell "$cell ok=$ok job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT" || true
  [ $ok = 1 ] || FAIL=$((FAIL + 1))
done
/home/smarton/fasth3/tt-metal/python_env/bin/python $D/compare650.py $R > $D/compare650${CHAIN_ROUND:+.$CHAIN_ROUND}.txt 2>&1 || FAIL=$((FAIL + 1))
exit 0
