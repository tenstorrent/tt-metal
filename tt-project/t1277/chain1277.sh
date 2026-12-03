#!/bin/bash
# chain1277.sh: task #1277's full-steps still-camera arms as blx04 broker jobs, one after another, base H3 full first
# (labels h3.d, v1n.d, v1nm025.d; one clip each, plan still-10-f49-d-s6), at most MAXJOBS started jobs in all (the
# task's stop condition: 4 jobs, 40 box-minutes). A job cut by a preempt, a kill or its own clock is retried while a
# job is left; any other failure stops the chain. Each submit posts the task's 'LINE:' note.
# Launch: ttp detach chain1277 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1277/chain1277.sh
# Rerun unchanged after a reboot: recorded jobs are adopted (chain_job), kept clips are skipped.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1277; P=/home/smarton/fasth3/tt-metal/tt-project
SHA=4e1ea29b1714b0c15ccbcf8f19fb4981a3c03b08; PLAN=still-10-f49-d-s6; MAXJOBS=4; MAXSUBMITS=10; N=chain1277
export FH_URGENT_TASK=t1277
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=360; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=3
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
ran() { sort -u $D/$N.ran 2>/dev/null | grep -c . || true; }
kept() { [ -s "$R/out/$1/${1%%.*}-$PLAN.json" ]; }
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
ahead() {  # the running job and the queued jobs before ours, as 'job <id> (<whose>)'
  tt-device-mcp status 2>/dev/null | awk -v id="$1" '
    function who(s) { if (match(s, /tt-project\/t[0-9]+\//)) return "FastH3 " substr(s, RSTART + 11, RLENGTH - 12)
      if (s ~ /\/sulphur\//) return "sulphur"; if (s ~ /\/quad\//) return "quad"; if (s ~ /fabric-check/) return "fabric check"; return "another tenant" }
    /^RUNNING/ { sec = "r"; next } /^QUEUED/ { sec = "q"; next } /^RECENT/ { exit }
    sec == "r" && $1 ~ /^[0-9]+$/ && $1 != id { out = out (out ? ", " : "") "job " $1 " running (" who($0) ")" }
    sec == "q" && $2 ~ /^[0-9]+$/ { if ($2 == id) { f = 1; exit } out = out (out ? ", " : "") "job " $2 " queued (" who($0) ")" }
    END { print (out ? out : "nothing") }'
}
submit() {  # the submit script, and the LINE note the moment the broker has the job
  local out rc=0 id
  out=$($D/blx04-submit.sh "$1" 2>&1) || rc=$?
  printf '%s\n' "$out"
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  [ -z "$id" ] || ttp note "LINE: task #1277 blx04 job $id ($LABEL, full-steps still-camera alley clip, 600 s preemptable) submitted $(now); ahead of it: $(ahead "$id"); no job of task 1253 was queued or running at the submit" >> $D/$N.log 2>&1 || true
  return $rc
}
k=$(cut -f1 $CHAIN_STATE 2>/dev/null | grep -E "^$N\.[0-9]+$" | sort -u | grep -c . || true); k=${k:-0}
case "$(tail -1 $CHAIN_STATE 2>/dev/null | cut -f2)" in job | pending) k=$((k - 1)) ;; esac
for LABEL in h3.d v1n.d v1nm025.d; do
  spec=$D/spec-$LABEL.txt
  printf 'ID=t1277-%s\nTASK=t1277\nCONFIG=t1277-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1277.sh %s %s 570 %s\n' \
    $LABEL $LABEL $R $P/t636/env636.yaml $D "$SHA" $LABEL "$PLAN" > $spec.tmp && mv $spec.tmp $spec
  while ! kept $LABEL; do
    [ "$(ran)" -lt "$MAXJOBS" ] || { say "job cap $MAXJOBS reached before $LABEL was kept"; FAIL=16; exit 0; }
    [ "$k" -lt "$MAXSUBMITS" ] || { say "submit cap $MAXSUBMITS reached before $LABEL was kept"; FAIL=12; exit 0; }
    k=$((k + 1))
    bash $D/run1277.sh "$SHA" $LABEL check "$PLAN" >> $D/$N.log 2>&1 || { say "$N.$k input check of $LABEL failed (nothing submitted): $(tail -1 $D/$N.log | cut -c1-300)"; FAIL=13; exit 0; }
    rc=0; chain_job $N.$k submit $spec < /dev/null || rc=$?
    [ -n "$CHAIN_JOB_ID" ] || { say "$N.$k ($LABEL): no job id (rc=$rc): chain stops"; FAIL=12; exit 0; }
    L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
    if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
      say "$N.$k job=$CHAIN_JOB_ID ($LABEL) cancelled in the queue (no job ran); submits again in 5 min"; sleep 300; continue; fi
    if [ "$CHAIN_JOB_STATUS" = expired ]; then say "$N.$k job=$CHAIN_JOB_ID ($LABEL) expired in the queue with a host reboot (no job ran)"; continue; fi
    new=1; grep -qx "$CHAIN_JOB_ID" $D/$N.ran 2>/dev/null && new=0
    echo "$CHAIN_JOB_ID" >> $D/$N.ran
    if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 5 || echo 60)); then
      printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
      say "device fault after our job $CHAIN_JOB_ID ($LABEL): stopped, no retry"; FAIL=99; exit 0
    fi
    why=; [ ! -s $R/out/$LABEL/stopped ] || why=" ($(head -c 300 $R/out/$LABEL/stopped | tr '\n' ' '))"
    state=$(kept $LABEL && echo "clip kept" || echo "no clip kept")
    if [ $new = 1 ]; then
      say "$N.$k job=$CHAIN_JOB_ID label=$LABEL status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04: $state$why"
      ttp note "task #1277: blx04 job $CHAIN_JOB_ID ($LABEL) ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): $state$why" >> $D/$N.log 2>&1 || true
    fi
    [ "$CHAIN_JOB_EXIT" != 0 ] || break
    if [ "$CHAIN_JOB_EXIT" = 7 ] || [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; then
      say "job $CHAIN_JOB_ID ($LABEL) cut by its clock, a preempt or a kill (status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT): retried if a job is left"
      sleep 120  # users go first: the next job waits its turn
      continue
    fi
    FAIL=1; say "job $CHAIN_JOB_ID ($LABEL) ended ${CHAIN_JOB_EXIT:-unsubmitted}: chain stops, no retry"; exit 0
  done
  kept $LABEL || { say "$LABEL: the job ended 0 without a kept clip: chain stops"; FAIL=6; exit 0; }
done
say "chain done fail=$FAIL jobs=$(ran): all three clips kept"
