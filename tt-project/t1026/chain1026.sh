#!/bin/bash
# t1026 copy of t1022's chain1022.sh: broker jobs of run1026.sh, label oldcases (arms D and T on 12 cases each),
# resubmitted until both arms are on disk, at most 6 jobs that started. While it runs, collect1026.py links the
# finished clips into the user's folder every 20 s and notes each arm as it completes.
# Since the coordinator update of 21:18 PST 11-29 (message id 1761): arms D and T only, and a new job is submitted
# only (1) while the user's folder lacks a D or T clip, (2) once the broker lists a job of task 1029 and one of task
# 1030 (the root-cause jobs go first) or at 22:00 PST 11-29, whichever is first, and (3) after run1026.sh's input
# check passed on the host. A job recorded in the state file (job 540, running at the relaunch) is adopted as it is.
# The rest of this text is t1022's.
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
FAIL=0; DONE=0
DEST=/home/smarton/fasth3/private/lowres-first2-v1t-10s-old-cases
RELEASE_AT=${T1026_RELEASE_AT:-1796018400}  # 22:00 PST 11-29
have_all() {  # 12 D and 12 T clips in the user's folder (the collector links a clip only once its results row exists)
  local i
  for i in 1 2; do python3 $D/collect1026.py >> $D/collect1026.log 2>&1 || true; sleep 2; done
  [ "$(ls $DEST/D_ex*_s*.mp4 2>/dev/null | wc -l)" -ge 12 ] && [ "$(ls $DEST/T_ex*_s*.mp4 2>/dev/null | wc -l)" -ge 12 ]
}
release_wait() {
  local s
  while [ "$(date +%s)" -lt "$RELEASE_AT" ]; do
    s=$(timeout 40 tt-device-mcp status 2>/dev/null || true)
    case $s in *tt-project/t1029/*) case $s in *tt-project/t1030/*) echo "jobs of t1029 and t1030 are in the broker's lists"; return 0 ;; esac ;; esac
    sleep 30
  done
  echo "22:00 PST reached without both"
}
inputs_ok() {
  local bad; bad=$(find $R -maxdepth 5 -xtype l 2>/dev/null | head -5)
  [ -z "$bad" ] || { echo "broken links under $R: $bad"; return 1; }
  T1026_CHECK_ONLY=1 bash $D/run1026.sh "$SHA" $LABEL 2>&1 | tail -2; [ "${PIPESTATUS[0]}" = 0 ]
}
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
  if ! grep -q "^$LABEL.$t"$'\t'"job" "$CHAIN_STATE" 2>/dev/null; then  # a new submit, not a recorded job
    if have_all; then DONE=1; echo "arms D and T are in $DEST (24 clips): no further job $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results; break; fi
    echo "$LABEL.$t waits for the root-cause jobs: $(release_wait) $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
    why=$(inputs_ok) || { echo "$LABEL.$t not submitted, input check: $why" >> $D/$N.results
      ttp progress report failure --key t1026-inputs "t1026 chain stopped before a resubmit: input check failed: ${why:0:300}" || true; FAIL=12; exit 0; }
  fi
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
  [ "$CHAIN_JOB_EXIT" = 0 ] && break  # the driver's own end: every arm of its list on disk
  [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ] || [ "$CHAIN_JOB_EXIT" = 7 ] || break
  [ "$CHAIN_JOB_EXIT" = 7 ] || sleep 120  # a user's job took the box (users go first): the next try waits its turn and resumes
done
[ $DONE = 1 ] || ! have_all || DONE=1  # a last job that ended by its budget with both arms complete
k=failure; { [ "$CHAIN_JOB_EXIT" = 0 ] || [ $DONE = 1 ]; } && k=result
ttp progress report $k --key t1026-$LABEL "blx04 job $CHAIN_JOB_ID ($LABEL, 10 s, at ${SHA:0:11}): exit=$CHAIN_JOB_EXIT status=$CHAIN_JOB_STATUS, arms D and T complete: $([ $DONE = 1 ] && echo yes || echo no)" || true
[ "$CHAIN_JOB_EXIT" = 0 ] || [ $DONE = 1 ] || { FAIL=1; echo "$LABEL ended $CHAIN_JOB_EXIT" >> $D/$N.results; }
echo "chain done fail=$FAIL $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
