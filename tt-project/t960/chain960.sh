#!/bin/bash
# t960 chain on blx04 (from t933's chain933.sh): broker jobs, one at a time (run960.sh, one model load each).
#   chain960.sh <name> <commit>      (the name names the chain's files, chain960<name>.*)
# 1. `one` (600 s): the 12 shapes in one ref2va process, both served rounds. If its 600 s end it:
#    - both the warm-up and the first served round ran (every shape served once): `one2` (600 s), the same process
#      with the rounds in the other order, for the rest;
#    - else 600 s cannot hold the 12 shapes once: `one` again with 900 s, once (the task's spec allows this one
#      job; never more, user msg #945). The 600 s job's records are kept as results.600.jsonl.
#    chain960<name>.one.end is written when this stage ended (its text: ok or failed).
# 2. `default` (600 s): the 10 s default on a t2va pipeline.
# A job a user's job stopped is submitted again, up to 3 times; one that ran and failed is not. Relaunch unchanged
# after a reboot: chainlib adopts a job already submitted.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t960; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain960${1:?name}; SHA=${2:?commit}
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
  printf 'ID=t960-%s\nTASK=t960\nCONFIG=t960-%s\nTIMEOUT=%s\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run960.sh %s %s%s\n' \
    "$label" "$label" "$limit" $R $P/t636/env636.yaml $D "$plan" "$SHA" "${budget:+ $budget}" > $spec
  for t in 1 2 3; do
    rc=0; chain_job $label.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$label" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t960-safety "device fault after our job $CHAIN_JOB_ID ($label): stopped, no retry" || true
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
  ttp progress report $k --key t960-$label "device check, plan $plan at $SHA: ok=$OK, last job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT, done=$([ -e $R/out/$plan/done ] && echo yes || echo no), served=$(served $plan)" || true
  [ $OK = 1 ] || { FAIL=$((FAIL + 1)); echo "$label failed" >> $D/$N.results; }
}
line one one 600
if [ $OK = 1 ] && [ ! -e $R/out/one/done ]; then
  if [ "$(served one)" -ge 12 ]; then
    line one2 one2 600
  elif [ -n "$NO900" ]; then  # the one 900 s run is spent (job 068): never a second
    echo "one: 600 s ended it before every shape was served once ($(cat $R/out/one/stopped)); no 900 s rerun" >> $D/$N.results
    FAIL=$((FAIL + 1))
  else
    cp $R/out/one/results.jsonl $R/out/one/results.600.jsonl; cp $R/out/one/stopped $R/out/one/stopped.600
    echo "one: 600 s ended it before every shape was served once ($(cat $R/out/one/stopped)): 900 s, once" >> $D/$N.results
    line one-900 one 900 870
  fi
fi
[ $FAIL = 0 ] && echo ok > $D/$N.one.end || echo failed > $D/$N.one.end
[ -n "$NO_DEFAULT" ] || line default default 600
echo "chain done fail=$FAIL $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
