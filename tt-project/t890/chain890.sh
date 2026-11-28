#!/bin/bash
# t890 chain on blx04 (from t880's chain880.sh): one broker job at a time (run890.sh: one model load, the pre-pass
# arms of drive_t890.py as blocks at 10 s, then the clips for the quality check), resubmitted while clips are left
# and the last job added gens. Users' jobs and the other FastH3 chains share the broker: blx04-submit.sh refuses
# while a FastH3 job runs or waits there, and chain_job tries again. Plan: 2 jobs (a third only when the queue or
# a preempt cut one short). Relaunch unchanged after a reboot: chainlib adopts jobs already submitted.
# A device fault stops it (no retry).
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t890; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain890
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=480; CHAIN_SUBMIT_WAIT=20; CHAIN_PLAN=2
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
gens() { [ -f $R/out/results.jsonl ] && wc -l < $R/out/results.jsonl || echo 0; }
line() {  # <tries>
  local tries=$1 key=ab spec=$D/spec-ab.txt ok=0 t before rc ev k
  [ ! -e $R/out/done ] || { echo "$key already done" >> $D/$N.results; return 0; }
  printf 'ID=t890-%s\nTASK=t890\nCONFIG=t890-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run890.sh\n' \
    "$key" "$key" $R $P/t636/env636.yaml $D > $spec
  for t in $(seq $tries); do
    before=$(gens); rc=0; chain_job $key.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$key" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t890-safety "device fault after our job $CHAIN_JOB_ID ($key): stopped, no retry" || true
      FAIL=99; exit 0
    fi
    echo "$key.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc done=$([ -e $R/out/done ] && echo yes || echo no) gens=$before->$(gens) box=blx04 $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
    [ -n "$CHAIN_JOB_ID" ] || break
    [ -e $R/out/done ] && { ok=1; break; }
    sleep 20  # box order: let the other chains' submits in first
    if [ "$(gens)" -le "$before" ]; then
      # killed before its first clip: a user's job took the box (users go first); the next try waits its turn
      [ "$CHAIN_JOB_STATUS" = killed ] && { sleep 120; continue; }
      echo "$key.$t made no progress: line stopped" >> $D/$N.results; break
    fi
  done
  k=failure; [ $ok = 1 ] && k=result
  ttp progress report $k --key t890-$key "$key ok=$ok, last job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT, gens $(gens)" || true
  [ $ok = 1 ] || { FAIL=$((FAIL + 1)); echo "$key failed" >> $D/$N.results; }
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { echo "blx04 still held or not healthy after 8 h: nothing submitted" >> $D/$N.results; FAIL=11; exit 0; }
  sleep 120; done
mkdir -p $R
line 4
echo "chain done fail=$FAIL $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
