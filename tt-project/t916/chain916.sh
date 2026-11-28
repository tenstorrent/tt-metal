#!/bin/bash
# t916 chain on blx04 (from t908's chain908.sh): one broker job at a time (run916.sh: one model load, one ring
# attention matmul fidelity, LightX2V Sol d2 and dense blocks, 10 s and 6 s, text and image jobs). Order: hifi,
# lofi, then one spare job for an arm that ran out of time or was preempted. At most 3 jobs that ran clips in all
# (the task's box budget). Users' jobs and the other FastH3 chains share the broker: blx04-submit.sh refuses while
# a FastH3 job runs or waits there, and chain_job tries again.
# Relaunch unchanged after a reboot: chainlib adopts jobs already submitted. A device fault stops it (no retry).
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t916; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain916
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=400; CHAIN_SUBMIT_WAIT=45; CHAIN_PLAN=3
FAIL=0; RAN=0; MAXRAN=3; STOPPED=
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
gens() { [ -f $R/out/$1/results.jsonl ] && wc -l < $R/out/$1/results.jsonl || echo 0; }
line() {  # <arm> <pass>: one job that runs clips; a job killed before its first clip is tried again (3 in all)
  local arm=$1 pass=$2 spec=$D/spec-$1.txt t before rc ev
  [ ! -e $R/out/$arm/done ] || return 0
  case " $STOPPED " in *" $arm "*) return 0;; esac
  printf 'ID=t916-%s\nTASK=t916\nCONFIG=t916-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run916.sh %s\n' \
    "$arm" "$arm" $R $P/t636/env636.yaml $D "$arm" > $spec
  for t in 1 2 3; do
    [ $RAN -lt $MAXRAN ] || { echo "$arm.p$pass.$t not submitted: $MAXRAN jobs ran clips already" >> $D/$N.results; return 0; }
    before=$(gens $arm); rc=0; chain_job $arm.p$pass.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$arm" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t916-safety "device fault after our job $CHAIN_JOB_ID ($arm): stopped, no retry" || true
      FAIL=99; exit 0
    fi
    echo "$arm.p$pass.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc done=$([ -e $R/out/$arm/done ] && echo yes || echo no) gens=$before->$(gens $arm) box=blx04 $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
    [ -n "$CHAIN_JOB_ID" ] || { STOPPED="$STOPPED $arm"; return 0; }
    sleep 45  # box order: let the other chains' submits in first
    if [ "$(gens $arm)" -gt "$before" ]; then RAN=$((RAN + 1)); return 0; fi
    # killed before its first clip: a user's job took the box (users go first); the next try waits its turn
    [ "$CHAIN_JOB_STATUS" = killed ] && { sleep 120; continue; }
    echo "$arm.p$pass.$t made no progress: line stopped" >> $D/$N.results; STOPPED="$STOPPED $arm"; return 0
  done
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { echo "blx04 still held or not healthy after 8 h: nothing submitted" >> $D/$N.results; FAIL=11; exit 0; }
  sleep 120; done
mkdir -p $R
line hifi 1
line lofi 1
line hifi 2
line lofi 2
for arm in hifi lofi; do
  if [ -e $R/out/$arm/done ]; then ttp progress report result --key t916-$arm "$arm done, $(gens $arm) gens" || true
  else FAIL=$((FAIL + 1)); echo "$arm not finished: $(gens $arm) gens" >> $D/$N.results
    ttp progress report failure --key t916-$arm "$arm not finished: $(gens $arm) gens recorded" || true; fi
done
echo "chain done fail=$FAIL ran=$RAN $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
