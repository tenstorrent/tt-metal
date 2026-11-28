#!/bin/bash
# t977 chain on blx04 (from t960's chain960.sh): one preemptable broker job of 600 s (run977.sh cell, one model load).
#   chain977.sh <name> <commit>      (the name names the chain's files, chain977<name>.*)
# A job a user's job stopped is submitted again, up to 3 times; one that ran and failed is not. Relaunch unchanged
# after a reboot: chainlib adopts a job already submitted.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t977; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain977${1:?name}; SHA=${2:?commit}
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
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { echo "blx04 still held or not healthy after 8 h: nothing submitted" >> $D/$N.results; FAIL=11; exit 0; }
  sleep 120; done
mkdir -p $R
served() { grep -c '"phase": "seq".*"wall_s"\|"wall_s".*"phase": "seq"' $R/out/$1/results.jsonl 2>/dev/null || true; }
OK=0
line() {  # <label> <plan> <limit s> [budget s]: sets OK
  local label=$1 plan=$2 limit=$3 budget=$4 spec=$D/spec-$1.txt t rc ev k
  OK=0
  printf 'ID=t977-%s\nTASK=t977\nCONFIG=t977-%s\nTIMEOUT=%s\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run977.sh %s %s%s\n' \
    "$label" "$label" "$limit" $R $P/t636/env636.yaml $D "$plan" "$SHA" "${budget:+ $budget}" > $spec
  for t in 1 2 3; do
    rc=0; chain_job $label.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$label" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t977-safety "device fault after our job $CHAIN_JOB_ID ($label): stopped, no retry" || true
      FAIL=99; echo failed > $D/$N.one.end; exit 0
    fi
    # a plan that ran out of its time wrote `stopped`: its gens so far count
    [ -e $R/out/$plan/done ] || [ -e $R/out/$plan/stopped ] && OK=1
    echo "$label.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc done=$([ -e $R/out/$plan/done ] && echo yes || echo no) lines=$(wc -l < $R/out/$plan/results.jsonl 2>/dev/null || echo 0) served=$(served $plan) box=blx04 $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
    [ $OK = 1 ] && break
    [ "$CHAIN_JOB_STATUS" = killed ] || break
    sleep 120  # a user's job took the box (users go first): the next try waits its turn
  done
  k=failure; [ $OK = 1 ] && k=result
  ttp progress report $k --key t977-$label "device check, plan $plan at $SHA: ok=$OK, last job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT, done=$([ -e $R/out/$plan/done ] && echo yes || echo no), served=$(served $plan)" || true
  [ $OK = 1 ] || { FAIL=$((FAIL + 1)); echo "$label failed" >> $D/$N.results; }
}
line cell cell 600
echo "chain done fail=$FAIL $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
