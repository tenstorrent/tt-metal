#!/bin/bash
# t764 second chain on blx04: after chain764 ends, the tau sweep jobs (eager Sol gens, masks and Q/K dump) on the
# after tree (the before tree if after-243 did not pass). Same rules as chain764.sh.
# Relaunch unchanged after a reboot: chainlib adopts jobs already submitted. CHAIN_MODES picks units (<tree>-<frames>).
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t764
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/chain764b.done; rm -f "$M"
CHAIN_STATE=${CHAIN_STATE:-$D/chain764b.state}; CHAIN_LOG=$D/chain764b.log; CHAIN_SSH=
SUB=$D/blx04-submit.sh
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
while [ ! -s $D/chain764.done ]; do sleep 60; done
[ ! -e $D/chain764.safety_stop ] || { echo "chain764 safety stop: no sweep" >> $CHAIN_LOG; FAIL=99; exit 0; }
TR=after; grep -q "^after-243 ok=1" $D/chain764.results || TR=before
echo "sweep on tree $TR" >> $CHAIN_LOG
device_fault_after() {
  local id=$1 L; sleep 240
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  tt-device-mcp status 30 2>&1 | sed -n '/^RECENT/,$p' | awk -v id="$id" '$3 ~ /^[0-9]+$/ && $3+0 > id+0' \
    | grep -iE 'power-cycle|fell off' && return 0
  return 1
}
for m in ${CHAIN_MODES:-243-A 243-B 158-A}; do
  f=${m%-*}; ok=0; out=$(ls -d $R/out_${TR}_f${f}_sweep_* 2>/dev/null | head -1)
  sed "s/@TREE@/$TR/" $D/spec-sweep-$m.tmpl > $D/spec-sweep-$m.txt
  for t in 1; do
    if chain_job ${CHAIN_ROUND:+$CHAIN_ROUND.}sweep-$m.$t $SUB "$D/spec-sweep-$m.txt"; then ok=1; fi
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID"); then
      printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$m" "$ev" > $D/chain764b.safety_stop
      echo "$m SAFETY STOP job=$CHAIN_JOB_ID: $ev" >> $D/chain764b.results
      ttp progress report failure --key t764-safety "device fault after our job $CHAIN_JOB_ID ($m): stopped, no retry" || true
      FAIL=99; exit 0
    fi
    [ $ok = 1 ] && break
    case "$CHAIN_JOB_STATUS" in killed|preempted|timeout|timed_out) break;; esac
    break
  done
  echo "$m ok=$ok job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT" >> $D/chain764b.results
  k=failure; [ $ok = 1 ] && k=result
  ttp progress report $k --key t764-sweep-$m "$m ok=$ok job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT" || true
  [ $ok = 1 ] || FAIL=$((FAIL + 1))
done
