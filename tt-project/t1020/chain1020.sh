#!/bin/bash
# t1020 chain on blx04 (from t1006's chain1006.sh): broker jobs of run1020.sh (600 s limit, budget 570), label ab
# (arms dense and def on 20 seeds) or cause (arms F, L and T: two jobs). A job a user's job preempted (status killed) or one that
# ended itself out of time (exit 7) is resubmitted and resumes with the clips it had not finished: at most 3 jobs.
#   chain1020.sh <commit> [label, default ab]
# Launch: ttp detach chain1020 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1020/chain1020.sh <commit> [label]
# State: chain1020<label>.state, results: chain1020<label>.results, end marker: chain1020<label>.done (0 = the last job ended 0)
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1020; P=/home/smarton/fasth3/tt-metal/tt-project
SHA=${1:?commit}; LABEL=${2:-ab}; N=chain1020$LABEL
export FH_URGENT_TASK=t1020
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=${T1020_TRIES:-160}; CHAIN_SUBMIT_WAIT=${T1020_WAIT:-45}; CHAIN_PLAN=1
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
spec=$D/spec-$LABEL.txt
printf 'ID=t1020-%s\nTASK=t1020\nCONFIG=t1020-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1020.sh %s %s\n' \
  $LABEL $LABEL $R $P/t636/env636.yaml $D "$SHA" $LABEL > $spec
for t in 1 2 3; do
  rc=0; chain_job $LABEL.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
  if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
    printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
    ttp progress report failure --key t1020-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
    FAIL=99; exit 0
  fi
  echo "$LABEL.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04 $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
  [ "$CHAIN_JOB_EXIT" = 0 ] && break
  [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_EXIT" = 7 ] || break
  [ "$CHAIN_JOB_STATUS" = killed ] && sleep 120  # a user's job took the box (users go first): the next try waits its turn and resumes
done
k=failure; [ "$CHAIN_JOB_EXIT" = 0 ] && k=result
ttp progress report $k --key t1020-$LABEL "blx04 job $CHAIN_JOB_ID ($LABEL, 10 s, at ${SHA:0:11}): exit=$CHAIN_JOB_EXIT status=$CHAIN_JOB_STATUS" || true
[ "$CHAIN_JOB_EXIT" = 0 ] || { FAIL=1; echo "$LABEL ended $CHAIN_JOB_EXIT" >> $D/$N.results; }
echo "chain done fail=$FAIL $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
