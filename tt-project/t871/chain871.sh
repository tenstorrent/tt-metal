#!/bin/bash
# t871 chain on blx04 for ab871.sh (the row-max cut's device proof and the unprofiled op rows): one broker job at a
# time, submitted again (at most 4 jobs) while units are left (exit 75 or a preempt); a later job skips the units
# already done. A refused submit (box busy, other FastH3 jobs waiting) is retried every minute for 90 min. After
# each job a note says what is measured so far (sum871.py). Relaunch unchanged after a reboot: chainlib adopts the
# job already submitted.
# Launch: ttp detach chain871 --idle-ok "waits on the blx04 broker" -- bash tt-project/t871/chain871.sh [NAME SPEC RESULTS-DIR]
# (second round, the reworked growth test: chain871b spec-ab871b.txt /home/smarton/fasth3/data/t871/ab2)
# State: NAME.state, results: NAME.results, end marker: NAME.done (0 = every unit done)
set -eo pipefail
N=${1:-chain871}
D=$(cd "$(dirname "$0")" && pwd); SPEC=$D/${2:-spec-ab871.txt}; AB=${3:-}
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=90; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=4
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
for t in 1 2 3 4; do
  rc=0; chain_job $N.$t $D/blx04-submit871.sh $SPEC < /dev/null || rc=$?
  echo "$N.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
  [ -n "$CHAIN_JOB_ID" ] || break
  s="t871 blx04 job $CHAIN_JOB_ID ended $(TZ=America/Los_Angeles date '+%H:%M PST') (exit ${CHAIN_JOB_EXIT:-?}): $(python3 $D/sum871.py $AB 2>&1 | cut -c1-900)"
  ttp note "$s" > /dev/null 2>&1 || true
  ttp obligation progress o93 "$s" > /dev/null 2>&1 || true
  [ $rc != 0 ] || { FAIL=0; break; }
  [ "$CHAIN_JOB_EXIT" != 1 ] || break   # a unit failed twice and nothing else is left: another job would change nothing
  if ev=$(device_fault_after "$CHAIN_JOB_ID"); then
    printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop; FAIL=99; break
  fi
done
