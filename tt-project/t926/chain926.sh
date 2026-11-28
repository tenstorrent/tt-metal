#!/bin/bash
# t926 chain on blx04 for ab926.sh (the per-call A/B of the sparse ring SDPA's planning: 5 arms x 3 rounds = 15 blocks):
# one broker job at a time, submitted again (at most 6 jobs) until one exits 0; a later job skips the blocks already
# in $R/ab/results.jsonl. It stops after 2 jobs in a row that added no block. A refused submit (box busy, another
# FastH3 job there, a t926 clip job waiting: the broker lock allows one t926 job at a time) is retried every minute
# for 90 min. Relaunch unchanged after a reboot: chainlib adopts the job already submitted.
# Launch: ttp detach chain926 --idle-ok "waits on the blx04 broker" -- bash tt-project/t926/chain926.sh
# State: chain926.state, results: chain926.results, end marker: chain926.done (0 = ok, 99 = device fault)
set -eo pipefail
N=chain926
D=$(cd "$(dirname "$0")" && pwd); SPEC=$D/spec-ab926.txt
R=/home/smarton/fasth3/data/t926; RES=$R/ab/results.jsonl
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=90; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=6
FAIL=1
trap 'echo $FAIL > "$M"' EXIT
mkdir -p $R/ab $R/tmp $R/home   # the job's work dir; nothing else is in it yet
blocks() { local n; n=$(grep -c '^{"arm"' $RES 2>/dev/null || true); echo ${n:-0}; }
device_fault_after() {
  local id=$1 L; sleep 120
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  tt-device-mcp status 30 2>&1 | sed -n '/^RECENT/,$p' | awk -v id="$id" '$3 ~ /^[0-9]+$/ && $3+0 > id+0' \
    | grep -iE 'power-cycle|fell off' && return 0
  return 1
}
idle=0; b0=$(blocks)
for t in 1 2 3 4 5 6; do
  rc=0; chain_job $N.$t $D/blx04-submit926.sh $SPEC < /dev/null || rc=$?
  b1=$(blocks)
  echo "$N.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc blocks $b0 -> $b1" >> $D/$N.results
  [ -n "$CHAIN_JOB_ID" ] || break
  [ $rc != 0 ] || { FAIL=0; break; }
  if ev=$(device_fault_after "$CHAIN_JOB_ID"); then
    printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop; FAIL=99; break
  fi
  if [ "$b1" -gt "$b0" ]; then idle=0; else idle=$((idle + 1)); fi
  [ $idle -lt 2 ] || break
  b0=$b1
done
