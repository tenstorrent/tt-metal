#!/bin/bash
# t789 chain on blx04 (from t793's): one broker job at a time for each line of a plan file, resubmitted (at most 4
# tries) while the config's done marker is missing and the job made progress (more gens, or it ran out of time or was
# preempted). Relaunch unchanged after a reboot: chainlib adopts jobs already submitted. A unit that fails is counted
# and the chain goes on; two failed units in a row or a device fault stop it (no retry).
# Usage: chain789.sh <plan>    plan lines: <model> <frames> <arm> <k> <seeds>   (run789.sh's arguments)
#                              or `post`: start post789.sh (CPU only) beside the next units; <plan>.done waits for it
set -eo pipefail
PLAN=${1:?plan}; N=$(basename "$PLAN" .plan)
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t789
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=320; CHAIN_SUBMIT_WAIT=45
FAIL=0; STREAK=0; POST=
trap 'rc=$?; [ -z "$POST" ] || wait $POST || true; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
mkdir -p $R
# kernel cache: start from t764's (same C++ as this tree's base), as hard links
[ -d $R/jit ] || { rm -rf $R/jit.tmp; cp -al /home/smarton/fasth3/data/t764/jit_after $R/jit.tmp && mv $R/jit.tmp $R/jit; }
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
while read -r model frames arm k seeds; do
  case "$model" in
    ''|\#*) continue;;
    post) nice -n 15 bash $D/post789.sh > $D/$N.post.log 2>&1 < /dev/null & POST=$!; continue;;
  esac
  key=$model-f$frames-$arm-k$k; out=$R/out/${model}_f${frames}_${arm}_k$k; spec=$D/spec-$N-$key.txt; ok=0
  gens() { if [ -f $out/results.jsonl ]; then wc -l < $out/results.jsonl; else echo 0; fi; }
  marks() { [ -e $out/done.s$seeds ]; }
  marks && { echo "$key already done" >> $D/$N.results; continue; }
  printf 'ID=t789-%s\nTASK=t789\nCONFIG=t789-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run789.sh %s %s %s %s %s\n' \
    "$key" "$key" $R /home/smarton/fasth3/tt-metal/tt-project/t636/env636.yaml $D $model $frames $arm $k $seeds > $spec
  for t in 1 2 3 4; do
    before=$(gens)
    rc=0; chain_job $key.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$key" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t789-safety "device fault after our job $CHAIN_JOB_ID ($key): stopped, no retry" || true
      FAIL=99; exit 0
    fi
    echo "$key.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc gens=$(gens) done=$(marks && echo 1 || echo 0) $(TZ=America/Los_Angeles date '+%m-%d %H:%M PST')" >> $D/$N.results
    [ -n "$CHAIN_JOB_ID" ] || break
    sleep 45  # box order: the other FastH3 chains retry their submits about every 45 s; let them in first
    marks && { ok=1; break; }
    if [ "$(gens)" -gt "$before" ] || [ "$CHAIN_JOB_EXIT" = 7 ] || echo "$CHAIN_JOB_STATUS" | grep -qiE 'preempt|killed|cancel'; then continue; fi
    echo "$key.$t made no progress" >> $D/$N.results; break
  done < /dev/null
  r=failure; [ $ok = 1 ] && r=result
  ttp progress report $r --key t789-$N-$key "$key ok=$ok last job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT" || true
  if [ $ok = 1 ]; then STREAK=0; else FAIL=$((FAIL + 1)); STREAK=$((STREAK + 1)); fi
  [ $STREAK -lt 2 ] || { echo "two failed units in a row: stopped" >> $D/$N.results; exit 0; }
done < "$PLAN"
