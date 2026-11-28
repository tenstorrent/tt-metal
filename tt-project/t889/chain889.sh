#!/bin/bash
# t889 chain on blx04 (from t857/chain857.sh): the landing head's e2e, one broker job at a time, resubmitted while the
# out folder's `complete` is missing, no check failed and jobs still make progress (a job is preemptable and resumes).
# Relaunch unchanged after a reboot: chainlib adopts jobs already submitted.
# Launch: ttp detach chain889 --idle-ok "waits on the build, then the blx04 broker" -- bash go889.sh
set -eo pipefail
SNAP=${1:?head}
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t889; O=$R/out_$SNAP
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/chain889.done; rm -f "$M"
CHAIN_STATE=$D/chain889.state; CHAIN_LOG=$D/chain889.log; CHAIN_SSH=
CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=30
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
device_fault_after() {
  local id=$1 L; sleep ${2:-120}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  tt-device-mcp status 30 2>&1 | sed -n '/^RECENT/,$p' | awk -v id="$id" '$3 ~ /^[0-9]+$/ && $3+0 > id+0' \
    | grep -iE 'power-cycle|fell off' && return 0
  return 1
}
progress() { { ls $O/gen_*.json $O/unit.done 2>/dev/null || true; } | wc -l; }  # a missing folder counts 0
spec=$D/spec-$SNAP.txt; ok=0; idle=0
printf 'ID=t889-%s\nTASK=t889\nCONFIG=t889-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run889.sh %s\n' \
  "$SNAP" "$SNAP" $R /home/smarton/fasth3/tt-metal/tt-project/t636/env636.yaml $D "$SNAP" > $spec
for t in 1 2 3 4 5; do
  [ ! -e $O/complete ] || { ok=1; break; }
  before=$(progress)
  rc=0; chain_job $SNAP.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
  w=120; [ "$CHAIN_JOB_EXIT" != 0 ] || w=20   # a clean job: one look at its broker log, no long wait
  if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $w); then
    printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/chain889.safety_stop
    ttp progress report failure --key t889-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
    FAIL=99; exit 0
  fi
  echo "$SNAP.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc progress=$before->$(progress) $(date '+%F %T %Z')" >> $D/chain889.results
  [ -n "$CHAIN_JOB_ID" ] || break
  [ ! -e $O/complete ] || { ok=1; break; }
  if ls $O/*.failed > /dev/null 2>&1; then echo "$SNAP.$t: a check failed: $(cd $O && ls *.failed | tr '\n' ' ')" >> $D/chain889.results; break; fi
  if [ "$(progress)" = "$before" ]; then idle=$((idle + 1)); else idle=0; fi
  [ $idle -lt 2 ] || { echo "$SNAP.$t: two jobs in a row made no progress" >> $D/chain889.results; break; }
done
k=failure; [ $ok = 1 ] && k=result
ttp progress report $k --key t889-$SNAP "$SNAP ok=$ok last job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT progress=$(progress)" || true
[ $ok = 1 ] || FAIL=1
