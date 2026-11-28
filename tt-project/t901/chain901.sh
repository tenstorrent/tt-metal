#!/bin/bash
# t901 chain on blx04 for ab901.sh (plan cache device tests and timing A/B): one broker job at a time, submitted again (at
# most 3 jobs) until one exits 0; a later job skips the blocks already done. A refused submit (box busy, another
# FastH3 job there) is retried every minute for 90 min. Relaunch unchanged after a reboot: chainlib adopts the job
# already submitted.
# Launch: ttp detach chain901 --idle-ok "waits on the blx04 broker" -- bash tt-project/t901/chain901.sh
# State: chain901.state, results: chain901.results, end marker: chain901.done (0 = ok)
set -eo pipefail
N=chain901
D=$(cd "$(dirname "$0")" && pwd); SPEC=$D/spec-ab901.txt
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=600; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=3
FAIL=1
trap 'echo $FAIL > "$M"' EXIT
device_fault_after() {
  local id=$1 L; sleep 120
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  tt-device-mcp status 30 2>&1 | sed -n '/^RECENT/,$p' | awk -v id="$id" '$3 ~ /^[0-9]+$/ && $3+0 > id+0' \
    | grep -iE 'power-cycle|fell off' && return 0
  return 1
}
for t in 1 2 3; do
  rc=0; chain_job $N.$t $D/blx04-submit901.sh $SPEC < /dev/null || rc=$?
  echo "$N.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc" >> $D/$N.results
  [ -n "$CHAIN_JOB_ID" ] || break
  [ $rc != 0 ] || { FAIL=0; break; }
  if ev=$(device_fault_after "$CHAIN_JOB_ID"); then
    printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop; FAIL=99; break
  fi
done
