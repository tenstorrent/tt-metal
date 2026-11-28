#!/bin/bash
# t857 chain on blx04 (from t858/chain858.sh): the landing head's batched e2e check, one broker job at a time,
# resubmitted while the out folder's `complete` is missing and jobs still make progress (a job is preemptable and
# resumes). Relaunch unchanged after a reboot: chainlib adopts jobs already submitted.
# Launch: ttp detach chain857 --idle-ok "waits on the blx04 broker" -- bash <this file> [snap]
set -eo pipefail
SNAP=${1:-land}
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t857; O=$R/out_$SNAP
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/chain857.done; rm -f "$M"
CHAIN_STATE=$D/chain857.state; CHAIN_LOG=$D/chain857.log; CHAIN_SSH=
# a refused submit is retried every 30 s (coordinator: every 30-60 s), for up to 8 h of refusals
CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=30
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
device_fault_after() {
  local id=$1 L; sleep 120
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  tt-device-mcp status 30 2>&1 | sed -n '/^RECENT/,$p' | awk -v id="$id" '$3 ~ /^[0-9]+$/ && $3+0 > id+0' \
    | grep -iE 'power-cycle|fell off' && return 0
  return 1
}
progress() { { ls $O/gen_*.json 2>/dev/null || true; } | wc -l; }  # a missing folder counts 0
spec=$D/spec-$SNAP.txt; ok=0; idle=0
printf 'ID=t857-%s\nTASK=t857\nCONFIG=t857-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run857.sh %s\n' \
  "$SNAP" "$SNAP" $R /home/smarton/fasth3/tt-metal/tt-project/t636/env636.yaml $D "$SNAP" > $spec
for t in 1 2 3 4 5 6; do
  [ ! -e $O/complete ] || { ok=1; break; }
  before=$(progress)
  rc=0; chain_job $SNAP.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
  if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID"); then
    printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/chain857.safety_stop
    ttp progress report failure --key t857-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
    FAIL=99; exit 0
  fi
  echo "$SNAP.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc progress=$before->$(progress)" >> $D/chain857.results
  [ -n "$CHAIN_JOB_ID" ] || break
  [ ! -e $O/complete ] || { ok=1; break; }
  # a first job on a cold kernel cache may only compile: one job without progress is allowed, not two in a row
  if [ "$(progress)" = "$before" ]; then idle=$((idle + 1)); else idle=0; fi
  [ $idle -lt 2 ] || { echo "$SNAP.$t: two jobs in a row made no progress" >> $D/chain857.results; break; }
done
k=failure; [ $ok = 1 ] && k=result
ttp progress report $k --key t857-$SNAP "$SNAP ok=$ok last job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT clips=$(progress)" || true
[ $ok = 1 ] || FAIL=1
