#!/bin/bash
# t648 chain on blx04: stage, then one broker job at a time, then the CPU compare.
# Relaunch unchanged after a reboot: chainlib adopts jobs already submitted. CHAIN_MODES picks units (<cell>-<arm>[-<part>]).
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
B=${BUILD_RC:-/home/smarton/fasth3/tt-metal/tt-project/state/runs/2528/build648.rc}
while [ ! -s $B ]; do sleep 60; done
[ "$(cat $B)" = 0 ] || { echo "build rc $(cat $B)" >> $CHAIN_LOG; FAIL=1; exit 0; }
if ! $D/cpu648.sh > $D/cpu648.log 2>&1; then echo "cpu tests failed: $(tail -1 $D/cpu648.log)" >> $CHAIN_LOG; FAIL=1; exit 0; fi
echo "cpu tests: $(tail -1 $D/cpu648.log)" >> $CHAIN_LOG
git -C /home/smarton/fasth3/tt-metal/tt-project/worktrees/t648 rev-parse HEAD > $R/T648_COMMIT
[ -d $R/jit ] || { cp -al /home/smarton/fasth3/data/t636/jit $R/jit.tmp && mv $R/jit.tmp $R/jit; }
[ -e $R/kf.png ] || cp /home/smarton/fasth3/data/t636/kf.png $R/kf.png
echo "stage done commit=$(cat $R/T648_COMMIT)" >> $CHAIN_LOG
# Safety (coordinator 2026-11-13 14:40 PST): after each of OUR jobs, wait out the broker's post-job gate, then stop the
# whole chain (no retry) if our job's log or a later broker row shows a chip off the bus, a failed post-job reset or a
# power-cycle. Marker $D/chain648.safety_stop holds the evidence.
device_fault_after() {
  local id=$1 L; sleep 240
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  tt-device-mcp status 30 2>&1 | sed -n '/^RECENT/,$p' | awk -v id="$id" '$3 ~ /^[0-9]+$/ && $3+0 > id+0' \
    | grep -iE 'power-cycle|fell off' && return 0
  return 1
}
# Split cells (<cell>-<arm>-<part>; a: seed 0, b: seeds 1,2) so every job ends under ~1200 s (run648.sh header).
for m in ${CHAIN_MODES:-turbo-off-a turbo-on-a turbo-off-b turbo-on-b eros-off-a eros-on-a eros-off-b eros-on-b release-on e2e-on}; do
  cell=${m%%-*}; rest=${m#*-}; arm=${rest%%-*}; part=${rest#*-}; [ "$part" = "$rest" ] && part=
  ok=0; out=$R/out_${cell}_${arm}${part:+_$part}
  for t in 1 2; do
    if chain_job ${CHAIN_ROUND:+$CHAIN_ROUND.}$m.$t $SUB "$D/spec-$m.txt"; then ok=1; fi
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID"); then
      printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$m" "$ev" > $D/chain648.safety_stop
      echo "$m SAFETY STOP job=$CHAIN_JOB_ID: $ev" >> $D/chain648.results
      ttp progress report failure --key t648-safety "device fault after our job $CHAIN_JOB_ID ($m): stopped, no retry" || true
      FAIL=99; exit 0
    fi
    [ $ok = 1 ] && break
    # a killed, timed-out or preempted job, or a deterministic failure, is not retried
    case "$CHAIN_JOB_STATUS" in killed|preempted|timeout|timed_out) break;; esac
    # a self-timeout (run648.sh's budget) on the first try is a cold weight/JIT cache filling: retry once (t647/NOTES.md)
    if [ $t = 1 ] && grep -qE "^\[t648\] cell .* rc=124|Timeout >" $out/run.log 2>/dev/null \
       && ! grep -qE "TT_FATAL|TT_THROW|AssertionError" $out/run.log; then continue; fi
    if grep -qE "Traceback|TT_FATAL|TT_THROW|FAILED|AssertionError|Timeout" $out/run.log 2>/dev/null; then break; fi
  done
  echo "$m ok=$ok job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT" >> $D/chain648.results
  k=failure; [ $ok = 1 ] && k=result
  ttp progress report $k --key t648-$m "$m ok=$ok job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT" || true
  [ $ok = 1 ] || FAIL=$((FAIL + 1))
done
/home/smarton/fasth3/tt-metal/python_env/bin/python $D/compare648.py $R > $D/compare648.txt 2>&1 || FAIL=$((FAIL + 1))
exit 0
