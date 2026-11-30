#!/bin/bash
# t1026 copy of t1022's chain1022.sh: broker jobs of run1026.sh, label oldcases (arms D, F, T, S on 12 cases each),
# resubmitted until every arm is on disk, at most 6 jobs that started. While it runs, collect1026.py links the
# finished clips into the user's folder every 20 s and notes each arm as it completes. The rest of this text is t1022's.
#   chain1026.sh <commit> [label, default oldcases]
# Launch: ttp detach chain1026 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1026/chain1026.sh <commit>
#
# t1022 chain on blx04 (from t1020's chain1020.sh): broker jobs of run1022.sh (600 s limit, budget 570), label first2
# (arm A on 8 seeds, then arm S on 20 seeds: one job, about 320 s). A job a user's job preempted (status killed or
# preempted) or one that ended itself out of time (exit 7) is resubmitted and resumes with the clips it had not
# finished: at most 3 jobs that started. A job cancelled in the queue (sulphur's yield_guard keeps the queue empty
# while a load the user ordered runs) is no try: the next submit waits until the job that was running then has ended.
# A submit refused with exit 75 (sulphur's window on blx04, a held box) is retried every 60 s, up to 1000 times.
#   chain1022.sh <commit> [label, default first2]
# Launch: ttp detach chain1022 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1022/chain1022.sh <commit> [label]
# State: chain1022<label>.state, results: chain1022<label>.results, end marker: chain1022<label>.done (0 = the last job ended 0)
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1022; P=/home/smarton/fasth3/tt-metal/tt-project
SHA=${1:?commit}; LABEL=${2:-oldcases}; N=chain1026$LABEL
export FH_URGENT_TASK=t1026
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=${T1022_TRIES:-1000}; CHAIN_SUBMIT_WAIT=${T1022_WAIT:-60}; CHAIN_PLAN=1
FAIL=0
( while :; do python3 $D/collect1026.py >> $D/collect1026.log 2>&1 || true; sleep 20; done ) & COLLECT=$!
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; kill $COLLECT 2>/dev/null; python3 $D/collect1026.py >> $D/collect1026.log 2>&1; echo $rc > "$M"' EXIT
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
printf 'ID=t1026-%s\nTASK=t1026\nCONFIG=t1026-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1026.sh %s %s\n' \
  $LABEL $LABEL $R $P/t636/env636.yaml $D "$SHA" $LABEL > $spec
running_id() { tt-device-mcp status 2>/dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } r && $1 ~ /^[0-9]+$/ { print $1; exit }'; }
ran=0; t=0
while [ $ran -lt 6 ] && [ $t -lt 40 ]; do
  t=$((t + 1))
  rc=0; chain_job $LABEL.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
  L=; [ -z "$CHAIN_JOB_ID" ] || L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
  if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
    hold=$(running_id); n=0
    echo "$LABEL.$t job=$CHAIN_JOB_ID cancelled in the queue (no try); waits for job ${hold:-none} to end $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
    while [ -n "$hold" ] && [ "$(running_id)" = "$hold" ] && [ $n -lt 90 ]; do n=$((n + 1)); sleep 60; done
    continue
  fi
  if [ "$CHAIN_JOB_STATUS" = expired ]; then  # the host rebooted while the job was queued (job 515, 20:12 PST 11-29): it never ran, no try
    echo "$LABEL.$t job=$CHAIN_JOB_ID expired in the queue with a host reboot (no try) $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
    continue
  fi
  ran=$((ran + 1))
  if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
    printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
    ttp progress report failure --key t1026-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
    FAIL=99; exit 0
  fi
  echo "$LABEL.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04 $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
  [ "$CHAIN_JOB_EXIT" = 0 ] && break
  [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ] || [ "$CHAIN_JOB_EXIT" = 7 ] || break
  [ "$CHAIN_JOB_EXIT" = 7 ] || sleep 120  # a user's job took the box (users go first): the next try waits its turn and resumes
done
k=failure; [ "$CHAIN_JOB_EXIT" = 0 ] && k=result
ttp progress report $k --key t1026-$LABEL "blx04 job $CHAIN_JOB_ID ($LABEL, 10 s, at ${SHA:0:11}): exit=$CHAIN_JOB_EXIT status=$CHAIN_JOB_STATUS" || true
[ "$CHAIN_JOB_EXIT" = 0 ] || { FAIL=1; echo "$LABEL ended $CHAIN_JOB_EXIT" >> $D/$N.results; }
echo "chain done fail=$FAIL $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
