#!/bin/bash
# t764 chain on blx04: wait for build764, stage the JIT caches, then one broker job at a time (before/after x 10 s/6 s).
# Relaunch unchanged after a reboot: chainlib adopts jobs already submitted. CHAIN_MODES picks units (<tree>-<frames>).
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t764
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/chain764.done; rm -f "$M"
CHAIN_STATE=${CHAIN_STATE:-$D/chain764.state}; CHAIN_LOG=$D/chain764.log; CHAIN_SSH=
SUB=$D/blx04-submit.sh
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
B=${BUILD_RC:-/home/smarton/fasth3/tt-metal/tt-project/state/runs/2933/build764.rc}
while [ ! -s $B ]; do sleep 60; done
[ "$(cat $B)" = 0 ] || { echo "build rc $(cat $B)" >> $CHAIN_LOG; FAIL=1; exit 0; }
for t in before after; do [ -d $R/jit_$t ] || { cp -al /home/smarton/fasth3/data/t648/jit $R/jit_$t.tmp && mv $R/jit_$t.tmp $R/jit_$t; }; done
echo "stage done before=$(cat $D/COMMIT.t764b) after=$(cat $D/COMMIT.t764)" >> $CHAIN_LOG
device_fault_after() {
  local id=$1 L; sleep 240
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  tt-device-mcp status 30 2>&1 | sed -n '/^RECENT/,$p' | awk -v id="$id" '$3 ~ /^[0-9]+$/ && $3+0 > id+0' \
    | grep -iE 'power-cycle|fell off' && return 0
  return 1
}
for m in ${CHAIN_MODES:-before-243 after-243 before-158 after-158}; do
  tr=${m%-*}; f=${m#*-}; ok=0; out=$R/out_${tr}_f$f
  for t in 1 2; do
    if chain_job ${CHAIN_ROUND:+$CHAIN_ROUND.}$m.$t $SUB "$D/spec-$m.txt"; then ok=1; fi
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID"); then
      printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$m" "$ev" > $D/chain764.safety_stop
      echo "$m SAFETY STOP job=$CHAIN_JOB_ID: $ev" >> $D/chain764.results
      ttp progress report failure --key t764-safety "device fault after our job $CHAIN_JOB_ID ($m): stopped, no retry" || true
      FAIL=99; exit 0
    fi
    [ $ok = 1 ] && break
    case "$CHAIN_JOB_STATUS" in killed|preempted|timeout|timed_out) break;; esac
    # a self-timeout on the first try is a cold weight/JIT cache filling: retry once
    if [ $t = 1 ] && grep -qE "^\[t764\] tree .* rc=124|Timeout >" $out/run.log 2>/dev/null \
       && ! grep -qE "TT_FATAL|TT_THROW|AssertionError" $out/run.log; then continue; fi
    break
  done
  echo "$m ok=$ok job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT" >> $D/chain764.results
  k=failure; [ $ok = 1 ] && k=result
  ttp progress report $k --key t764-$m "$m ok=$ok job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT" || true
  [ $ok = 1 ] || FAIL=$((FAIL + 1))
done
