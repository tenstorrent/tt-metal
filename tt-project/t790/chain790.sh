#!/bin/bash
# t790 chain on blx04 (chain793.sh's shape): one preemptable broker job at a time for each line of a plan file (one
# model load for every clip length of the line), resubmitted (at most 8 tries) while the unit's done marker is missing and the job made progress (more gens, or it ran out of time
# or was preempted). Relaunch unchanged after a reboot: chainlib adopts jobs already submitted. A unit that fails is
# counted and the chain goes on; two failed units in a row or a device fault stop it (no retry). After the last
# unit: post790.sh (VBench on CPU, contact sheets, audio levels, summary). State, log and results: data/t790/chain.
# Usage: chain790.sh <plan>    plan lines: <model> <frames[,frames]> <reps>   (run790.sh's arguments)
set -eo pipefail
PLAN=${1:?plan}; N=$(basename "$PLAN" .plan)
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t790; S=$R/chain; mkdir -p $S
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$S/$N.done; rm -f "$M"
CHAIN_STATE=$S/$N.state; CHAIN_LOG=$S/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=320; CHAIN_SUBMIT_WAIT=45
FAIL=0; STREAK=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
while read -r model frames reps; do
  case "$model" in ''|\#*) continue;; esac
  key=$model-f${frames//,/_}; spec=$S/spec-$N-$key.txt; ok=0
  gens() { local n; for n in ${frames//,/ }; do cat $R/out/${model}_f$n/results.jsonl 2>/dev/null || true; done | wc -l; }
  marks() { local n; for n in ${frames//,/ }; do [ -e $R/out/${model}_f$n/done.r$reps ] || return 1; done; }
  marks && { echo "$key already done" >> $S/$N.results; continue; }
  printf 'ID=t790-%s\nTASK=t790\nCONFIG=t790-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run790.sh %s %s %s\n' \
    "$key" "$key" $R /home/smarton/fasth3/tt-metal/tt-project/t636/env636.yaml $D $model $frames "$reps" > $spec
  for t in 1 2 3 4 5 6 7 8; do
    before=$(gens)
    rc=0; chain_job $key.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$key" "$ev" > $S/$N.safety_stop
      ttp progress report failure --key t790-safety "device fault after our job $CHAIN_JOB_ID ($key): stopped, no retry" || true
      FAIL=99; exit 0
    fi
    echo "$key.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc gens=$(gens) done=$(marks && echo 1 || echo 0) $(TZ=America/Los_Angeles date '+%m-%d %H:%M PST')" >> $S/$N.results
    [ -n "$CHAIN_JOB_ID" ] || break
    sleep 45  # box order: the other FastH3 chains retry their submits about every 45 s; let them in first
    marks && { ok=1; break; }
    if [ "$(gens)" -gt "$before" ] || [ "$CHAIN_JOB_EXIT" = 7 ] || echo "$CHAIN_JOB_STATUS" | grep -qiE 'preempt|killed|cancel'; then continue; fi
    echo "$key.$t made no progress" >> $S/$N.results; break
  done < /dev/null
  k=failure; [ $ok = 1 ] && k=result
  ttp progress report $k --key t790-$N-$key "$key ok=$ok last job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT" || true
  if [ $ok = 1 ]; then STREAK=0; else FAIL=$((FAIL + 1)); STREAK=$((STREAK + 1)); fi
  [ $STREAK -lt 2 ] || { echo "two failed units in a row: stopped" >> $S/$N.results; break; }
done < "$PLAN"
[ -n "$T790_NOPOST" ] || bash $D/post790.sh > $S/$N.post.log 2>&1 < /dev/null || echo "post790 rc=$?" >> $S/$N.results
[ -n "$T790_NOPOST" ] || ttp progress report result --key t790-$N-post "VBench, sheets and summary: $(tail -1 $S/$N.post.log | cut -c1-120)" || true
