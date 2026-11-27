#!/bin/bash
# t808 chain on blx04 (from t789's): one unit = one run808.sh config, one broker job at a time, resubmitted (at most
# 4 tries) while its done marker is missing and the job made progress (more gens, or it ran out of time or was
# preempted). Relaunch unchanged after a reboot: chainlib adopts the job already submitted. A device fault after our
# job stops the chain (no retry).
# Usage: chain808.sh <name> <frames> <forwards> <arms> [seeds=5] [base seeds=seeds]   (run808.sh's arguments)
# Writes <name>.results (one line per job), <name>.done (exit code: 0 done, 1 not done, 99 device fault).
set -eo pipefail
N=${1:?name}; FRAMES=${2:?frames}; FW=${3:?forwards}; ARMS=${4:?arms}; SEEDS=${5:-5}; BASE=${6:-$SEEDS}
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t808
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=320; CHAIN_SUBMIT_WAIT=45
FAIL=1
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
out=$R/out/f${FRAMES}_fw$FW; spec=$D/spec-$N.txt
gens() { if [ -f $out/results.jsonl ]; then wc -l < $out/results.jsonl; else echo 0; fi; }
marks() { [ -e $out/done.${ARMS//,/+} ]; }
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
printf 'ID=t808-%s\nTASK=t808\nCONFIG=t808-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run808.sh %s %s %s %s %s\n' \
  "$N" "$N" $R /home/smarton/fasth3/tt-metal/tt-project/t636/env636.yaml $D $FRAMES $FW $ARMS $SEEDS $BASE > $spec
for t in 1 2 3 4; do
  marks && { FAIL=0; break; }
  before=$(gens)
  rc=0; chain_job $N.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
  if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
    printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$N" "$ev" > $D/$N.safety_stop
    ttp progress report failure --key t808-safety "device fault after our job $CHAIN_JOB_ID ($N): stopped, no retry" || true
    FAIL=99; exit 0
  fi
  echo "$N.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc gens=$(gens) done=$(marks && echo 1 || echo 0) $(TZ=America/Los_Angeles date '+%m-%d %H:%M PST')" >> $D/$N.results
  [ -n "$CHAIN_JOB_ID" ] || break
  marks && { FAIL=0; break; }
  if [ "$(gens)" -gt "$before" ] || [ "$CHAIN_JOB_EXIT" = 7 ] || echo "$CHAIN_JOB_STATUS" | grep -qiE 'preempt|killed|cancel'; then
    ttp progress report result --key t808-$N-$t "$N job $CHAIN_JOB_ID: $(gens) gens so far, resubmitting" || true
    sleep 45  # box order: the other FastH3 chains retry their submits about every 45 s; let them in first
    continue
  fi
  echo "$N.$t made no progress" >> $D/$N.results; break
done
r=failure; [ $FAIL = 0 ] && r=result
ttp progress report $r --key t808-$N "$N done=$((1 - FAIL)) last job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT gens=$(gens)" || true
