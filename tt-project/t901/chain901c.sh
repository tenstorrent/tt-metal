#!/bin/bash
# t901 chain on blx04 for clip901.sh (clip-level A/B of the plan cache at 10 s), behind a clean chain901 (device tests
# and op-level A/B): one broker job at a time, at most 4, until one exits 0; a later job resumes from results.jsonl.
# Launch: ttp detach chain901c --idle-ok "waits on the blx04 broker" -- bash tt-project/t901/chain901c.sh
# State: chain901c.state, results: chain901c.results, end marker: chain901c.done (0 = ok, 2 = chain901 failed)
set -eo pipefail
N=chain901c
D=$(cd "$(dirname "$0")" && pwd); SPEC=$D/spec-clip901.txt
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=600; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=4
FAIL=1
trap 'echo $FAIL > "$M"' EXIT
until [ -e $D/chain901.done ]; do sleep 60; done
[ "$(cat $D/chain901.done)" = 0 ] || { echo "chain901 did not end clean: no clip A/B"; FAIL=2; exit 0; }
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
  rc=0; chain_job $N.$t $D/blx04-submit901.sh $SPEC < /dev/null || rc=$?
  echo "$N.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc" >> $D/$N.results
  [ -n "$CHAIN_JOB_ID" ] || break
  [ $rc != 0 ] || { FAIL=0; break; }
  if ev=$(device_fault_after "$CHAIN_JOB_ID"); then
    printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop; FAIL=99; break
  fi
done
