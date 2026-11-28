#!/bin/bash
# t880 chain on blx04 for the smoke of the default (from chain880.sh): two broker jobs, one at a time (run880d.sh, one
# model load each): plan default (no H3_SOL_* set: 6 s, 10 s, 6 s, 10 s, then the off switch at 6 s), then plan short
# (5 s and 4 s, default and off). A job a user's job stopped is submitted again, up to 3 times; one that ran and
# failed is not. Relaunch unchanged after a reboot: chainlib adopts a job already submitted.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t880; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain880d
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=160; CHAIN_SUBMIT_WAIT=45; CHAIN_PLAN=2
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { echo "blx04 still held or not healthy after 8 h: nothing submitted" >> $D/$N.results; FAIL=11; exit 0; }
  sleep 120; done
mkdir -p $R
FAIL=0
line() {  # <plan>
  local plan=$1 spec=$D/spec-$1.txt ok=0 t rc ev k
  printf 'ID=t880-%s\nTASK=t880\nCONFIG=t880-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run880d.sh %s\n' \
    "$plan" "$plan" $R $P/t636/env636.yaml $D "$plan" > $spec
  for t in 1 2 3; do
    rc=0; chain_job $plan.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$plan" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t880-safety "device fault after our job $CHAIN_JOB_ID ($plan): stopped, no retry" || true
      FAIL=99; exit 0
    fi
    echo "$plan.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc done=$([ -e $R/out/$plan/done ] && echo yes || echo no) gens=$(wc -l < $R/out/$plan/results.jsonl 2>/dev/null || echo 0) box=blx04 $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
    [ -e $R/out/$plan/done ] && { ok=1; break; }
    [ "$CHAIN_JOB_STATUS" = killed ] || break
    sleep 120  # a user's job took the box (users go first): the next try waits its turn
  done
  k=failure; [ $ok = 1 ] && k=result
  ttp progress report $k --key t880-$plan "smoke of the default, plan $plan: ok=$ok, last job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT" || true
  [ $ok = 1 ] || { FAIL=$((FAIL + 1)); echo "$plan failed" >> $D/$N.results; }
}
line default
line short
echo "chain done fail=$FAIL $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
