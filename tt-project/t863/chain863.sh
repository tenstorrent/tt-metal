#!/bin/bash
# t863 chain on blx04 (from t828's chain828.sh): one broker job at a time (run863.sh: one model load, every plan
# entry that fits), resubmitted while entries are left and the last job added gens. Users' jobs and the other
# FastH3 chains share the broker: blx04-submit.sh refuses while a FastH3 job runs or waits there, and chain_job
# tries again. One line: dense, card13 and 3 dense steps on the fox prompt, then dense and card13 on the speech and
# music prompts, the no-sinks arm last (a fault in it then costs no other clip). Relaunch unchanged after a reboot: chainlib adopts jobs already submitted. A device fault stops it
# (no retry).
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t863; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain863
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=160; CHAIN_SUBMIT_WAIT=45; CHAIN_PLAN=3
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
left() {  # <plan> <seeds>
  local e n=0
  for e in ${1//,/ }; do [ -e $R/out/v1/${e%%:*}/done.${e#*:}.${2//,/+} ] || n=$((n + 1)); done
  echo $n
}
gens() { local n=0 f; for f in $R/out/v1/*/results.jsonl; do [ -f "$f" ] && n=$((n + $(wc -l < "$f"))); done; echo $n; }
line() {  # <key> <plan> <tries> <seeds>
  local key=$1 plan=$2 tries=$3 seeds=$4 spec=$D/spec-$1.txt ok=0 t before rc ev k
  [ "$(left $plan $seeds)" != 0 ] || { echo "$key already done" >> $D/$N.results; return 0; }
  printf 'ID=t863-%s\nTASK=t863\nCONFIG=t863-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run863.sh %s %s\n' \
    "$key" "$key" $R $P/t636/env636.yaml $D "$plan" "$seeds" > $spec
  for t in $(seq $tries); do
    before=$(gens); rc=0; chain_job $key.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$key" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t863-safety "device fault after our job $CHAIN_JOB_ID ($key): stopped, no retry" || true
      FAIL=99; exit 0
    fi
    echo "$key.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc entries_left=$(left $plan $seeds) gens=$before->$(gens) box=blx04 $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
    [ -n "$CHAIN_JOB_ID" ] || break
    [ "$(left $plan $seeds)" = 0 ] && { ok=1; break; }
    sleep 45  # box order: let the other chains' submits in first
    if [ "$(gens)" -le "$before" ]; then
      # killed before its first clip: a user's job took the box (users go first); the next try waits its turn
      [ "$CHAIN_JOB_STATUS" = killed ] && { sleep 120; continue; }
      echo "$key.$t made no progress: line stopped" >> $D/$N.results; break
    fi
  done
  k=failure; [ $ok = 1 ] && k=result
  ttp progress report $k --key t863-$key "$key ok=$ok entries left $(left $plan $seeds), last job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT" || true
  [ $ok = 1 ] || { FAIL=$((FAIL + 1)); echo "$key failed" >> $D/$N.results; }
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { echo "blx04 still held or not healthy after 8 h: nothing submitted" >> $D/$N.results; FAIL=11; exit 0; }
  sleep 120; done
line all "dense:fox,card13:fox,d3:fox,dense:ex1+ex3+ex5+music,card13:ex1+ex3+ex5+music,ns:fox" 5 0,1
echo "chain done fail=$FAIL $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
