#!/bin/bash
# t773 chain on blx04, one broker job at a time: the two timing jobs (pre-pass share of the Sol step at 10 s and 6 s),
# then, only if the pre-pass costs at least 2% of the step at either length (report.py --gate), the mask and Q/K dump
# jobs for more prompts. Relaunch unchanged after a reboot: chainlib adopts jobs already submitted.
# CHAIN_MODES picks the units and skips the gate.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t773
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/chain773.done; rm -f "$M"
CHAIN_STATE=${CHAIN_STATE:-$D/chain773.state}; CHAIN_LOG=$D/chain773.log; CHAIN_SSH=
CHAIN_SUBMIT_WAIT=${CHAIN_SUBMIT_WAIT:-45}; CHAIN_SUBMIT_TRIES=${CHAIN_SUBMIT_TRIES:-160}
SUB=$D/blx04-submit.sh
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
device_fault_after() {
  local id=$1 L; sleep 240
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  tt-device-mcp status 30 2>&1 | sed -n '/^RECENT/,$p' | awk -v id="$id" '$3 ~ /^[0-9]+$/ && $3+0 > id+0' \
    | grep -iE 'power-cycle|fell off' && return 0
  return 1
}
run_units() {
  local m t ok ev k
  for m in "$@"; do
    ok=0
    for t in 1 2; do
      if chain_job ${CHAIN_ROUND:+$CHAIN_ROUND.}$m.$t $SUB "$D/spec-$m.txt"; then ok=1; fi
      if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID"); then
        printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$m" "$ev" > $D/chain773.safety_stop
        echo "$m SAFETY STOP job=$CHAIN_JOB_ID: $ev" >> $D/chain773.results
        ttp progress report failure --key t773-safety "device fault after our job $CHAIN_JOB_ID ($m): stopped, no retry" || true
        FAIL=99; exit 0
      fi
      [ $ok = 1 ] && break
      case "$CHAIN_JOB_STATUS" in killed|preempted|timeout|timed_out) break;; esac
      # a self-timeout on the first try is a cold weight/JIT cache filling: retry once
      if [ $t = 1 ] && grep -qE "^\[t773\] unit .* rc=124|Timeout >" $R/out_$m/run.log 2>/dev/null \
         && ! grep -qE "TT_FATAL|TT_THROW|AssertionError" $R/out_$m/run.log; then continue; fi
      break
    done
    echo "$m ok=$ok job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT" >> $D/chain773.results
    k=failure; [ $ok = 1 ] && k=result
    ttp progress report $k --key t773-$m "$m ok=$ok job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT" || true
    [ $ok = 1 ] || FAIL=$((FAIL + 1))
  done
}
if [ -n "$CHAIN_MODES" ]; then run_units $CHAIN_MODES; exit 0; fi
run_units time-243 time-158
python3 $D/report.py --gate >> $CHAIN_LOG 2>&1 || true
if grep -q '"go_on": true' $R/gate.json 2>/dev/null; then
  run_units dump-158-city dump-158-kitchen dump-158-fox1 dump-243-city
else
  echo "gate: pre-pass under 2% of the step (or no result): no dump jobs" >> $CHAIN_LOG
fi
