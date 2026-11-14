#!/bin/bash
# t659 chain on blx04: stage, (a) flow on the base tree (repro), then after the t659 build and CPU tests (b) flow and
# (c) e2e on the fixed tree. One broker job at a time. Relaunch unchanged after a reboot: chainlib adopts jobs already
# submitted. Launch: ttp detach chain659 --cores 32 --idle-ok "waits on the blx04 broker" -- bash <this>
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t659; P=/home/smarton/fasth3/tt-metal/tt-project
source $P/harness/templates/chain/chainlib.sh
M=$D/chain659.done; rm -f "$M"
CHAIN_STATE=${CHAIN_STATE:-$D/chain659.state}; CHAIN_LOG=$D/chain659.log; CHAIN_SSH=
SUB=$D/blx04-submit.sh
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
mkdir -p $R/tmp $R/dit_cache
# Stage: hard links of t648's JIT and DiT weight caches (same weights, read-mostly) and its keyframe.
[ -d $R/jit ] || { cp -al /home/smarton/fasth3/data/t648/jit $R/jit.tmp && mv $R/jit.tmp $R/jit; }
for f in eros turbo; do [ -d $R/dit_cache/$f ] || { cp -al /home/smarton/fasth3/data/t648/dit_cache/$f $R/dit_cache/$f.tmp && mv $R/dit_cache/$f.tmp $R/dit_cache/$f; }; done
[ -e $R/kf.png ] || cp /home/smarton/fasth3/data/t648/kf.png $R/kf.png
echo "stage done" >> $CHAIN_LOG
# Safety (coordinator 2026-11-13 14:40 PST, as t648): after each of OUR jobs, wait out the broker's post-job gate, then
# stop the whole chain (no retry) on a chip off the bus, a failed post-job reset or a power-cycle.
device_fault_after() {
  local id=$1 L; sleep 240
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  tt-device-mcp status 30 2>&1 | sed -n '/^RECENT/,$p' | awk -v id="$id" '$3 ~ /^[0-9]+$/ && $3+0 > id+0' \
    | grep -iE 'power-cycle|fell off' && return 0
  return 1
}
run_unit() {  # <cell>-<tree>; one try (no retries: a failure here is the finding)
  local m=$1 cell=${1%%-*} tree=${1#*-} out ok=0 rc
  out=$R/out_${cell}_$tree
  chain_job ${CHAIN_ROUND:+$CHAIN_ROUND.}$m.1 $SUB "$D/spec-$m.txt" && ok=1 || true
  if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID"); then
    printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$m" "$ev" > $D/chain659.safety_stop
    echo "$m SAFETY STOP job=$CHAIN_JOB_ID: $ev" >> $D/chain659.results
    ttp progress report failure --key t659-safety "device fault after our job $CHAIN_JOB_ID ($m): stopped, no retry" || true
    FAIL=99; exit 0
  fi
  local repro=0; grep -q "REPRO: audio CCL buffer not prepared" $out/run.log 2>/dev/null && repro=1
  local md5=$(grep -E '\.mp4$' $out/run.log 2>/dev/null | grep -E '^[0-9a-f]{32} ' | awk '{print $1":"$2}' | tr '\n' ' ')
  echo "$m ok=$ok job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT repro=$repro md5=${md5:-none}" >> $D/chain659.results
  ttp progress report result --key t659-$m "$m ok=$ok job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT repro=$repro" || true
  UNIT_OK=$ok
}
MODES=${CHAIN_MODES:-flow-base flow-fixed e2e-fixed}
for m in $MODES; do
  if [ "${m#*-}" = fixed ] && [ ! -e $R/T659_COMMIT ]; then
    # Gate: the t659 release build and the exact-id CPU tests pass before any job on the fixed tree.
    B=${BUILD_RC:-$D/build659.rc}
    while [ ! -s $B ]; do sleep 60; done
    [ "$(cat $B)" = 0 ] || { echo "build rc $(cat $B)" >> $CHAIN_LOG; FAIL=1; exit 0; }
    if ! $D/cpu659.sh > $D/cpu659.log 2>&1; then echo "cpu tests failed: $(tail -1 $D/cpu659.log)" >> $CHAIN_LOG; FAIL=1; exit 0; fi
    echo "cpu tests: $(tail -1 $D/cpu659.log)" >> $CHAIN_LOG
    git -C $P/worktrees/t659 rev-parse HEAD > $R/T659_COMMIT
    echo "fixed tree commit=$(cat $R/T659_COMMIT)" >> $CHAIN_LOG
  fi
  run_unit $m
  # (a) is expected to fail with the repro; (b) and (c) must pass.
  if [ "$m" = flow-base ]; then continue; fi
  [ "$UNIT_OK" = 1 ] || FAIL=$((FAIL + 1))
done
exit 0
