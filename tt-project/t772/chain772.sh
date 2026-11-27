#!/bin/bash
# t772 chain on blx04: one broker job at a time for each line of a plan file, resubmitted (at most 3 tries) while the
# arm's done marker is missing and results.jsonl still grows. Relaunch unchanged after a reboot: chainlib adopts
# jobs already submitted. A unit that fails is counted and the chain goes on; two failed units in a row or a
# device fault stop it (no retry).
# Usage: chain772.sh <plan>    plan lines: <model> <arm> <frames> <tasks> <seeds>   (run772.sh's arguments)
set -eo pipefail
PLAN=${1:?plan}; N=$(basename "$PLAN" .plan)
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t772
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=160; CHAIN_SUBMIT_WAIT=45
FAIL=0; STREAK=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
gens() { if [ -f "$1/results.jsonl" ]; then wc -l < "$1/results.jsonl"; else echo 0; fi; }
while read -r model arm frames tasks seeds; do
  case "$model" in ''|\#*) continue;; esac
  key=$model-$arm-f$frames; out=$R/out/${model}_f$frames/$arm; spec=$D/spec-$N-$key.txt; ok=0
  mark=$out/done.${tasks//,/+}.${seeds//,/+}
  [ -e "$mark" ] && { echo "$key already done" >> $D/$N.results; continue; }
  printf 'ID=t772-%s\nTASK=t772\nCONFIG=t772-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run772.sh %s %s %s %s %s\n' \
    "$key" "$key" $R /home/smarton/fasth3/tt-metal/tt-project/t636/env636.yaml $D $model $arm $frames "$tasks" "$seeds" > $spec
  for t in 1 2 3; do
    before=$(gens $out)
    rc=0; chain_job $key.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$key" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t772-safety "device fault after our job $CHAIN_JOB_ID ($key): stopped, no retry" || true
      FAIL=99; exit 0
    fi
    echo "$key.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc gens=$(gens $out) done=$([ -e $mark ] && echo 1 || echo 0)" >> $D/$N.results
    [ -n "$CHAIN_JOB_ID" ] || break
    sleep 45  # box order: the chains of #767-#769 and #773 retry their submits about every 45 s; let them in first
    [ -e "$mark" ] && { ok=1; break; }
    [ "$(gens $out)" -gt "$before" ] || { echo "$key.$t made no progress" >> $D/$N.results; break; }
  done < /dev/null
  k=failure; [ $ok = 1 ] && k=result
  ttp progress report $k --key t772-$N-$key "$key ok=$ok last job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT" || true
  if [ $ok = 1 ]; then STREAK=0; else FAIL=$((FAIL + 1)); STREAK=$((STREAK + 1)); fi
  [ $STREAK -lt 2 ] || { echo "two failed units in a row: stopped" >> $D/$N.results; exit 0; }
done < "$PLAN"
