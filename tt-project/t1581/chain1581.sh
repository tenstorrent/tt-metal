#!/bin/bash
# chain1581.sh <commit>
# Task 1581's one arm: HyperFlow Flash 10 s first + last with Sol attention as NVIDIA ships it for Flash (tau 1.25,
# forwards 1-2 dense, the first two and the last two blocks dense), label flashsol125, one blx04 job (600 s,
# preemptable) on the tree copy of <commit>. At most 2 jobs: a second one only after a preempt or a kill of the
# first (rule addendum /home/smarton/fasth3/private/flash/RULE-add-1581.txt); a job that ends by its own time
# budget with part of its plan (exit 7) is not followed by a second one, and the kept clips are read.
# It ends by writing /home/smarton/fasth3/data/t1581/RESULT.txt, whose last line is `CHAIN1581 DONE`.
#   ttp detach chain1581 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1581/chain1581.sh <commit>
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1581; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain1581; MAXJOBS=2; OPT=-; A=p; LABEL=flashsol125
SHA=$(cat $R/tree-$(echo "${1:?commit}" | cut -c1-12)/COMMIT 2>/dev/null)
[ -n "$SHA" ] || { echo "chain1581: no tree copy of $1 under $R: run prep1581.sh <commit> first"; exit 3; }
[ -e $R/jit.copied ] || { echo "chain1581: no kernel cache copy under $R: run prep1581.sh <commit> first"; exit 3; }
PLAN=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44,ex4s-n243-f6-e-s42,ex4s-n243-f6-e-s43
# One driver: a second call finds the first, waits for it to end and keeps its result: never two on one state file.
PIDF=$D/$N.pid; other=$(cat $PIDF 2>/dev/null || true)
if [ -n "$other" ] && [ "$other" != $$ ] && tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1581.sh "; then
  echo "$N: driver $other already runs; waiting for it $(TZ=America/Toronto date '+%H:%M EST')" >> $D/$N.log
  while tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1581.sh "; do sleep 20; done
  exit 0
fi
echo $$ > $PIDF
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; mv -f "$M" "$M.old" 2>/dev/null || true
rm -f $R/RESULT.txt
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=4
FAIL=0; nostart=0; FAULTS='fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl'
# A driver ended from outside (a reboot, a kill) before its last line leaves 75, never a clean 0.
ENDED=0; trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; [ $rc != 0 ] || [ $ENDED = 1 ] || rc=75; echo $rc > "$M"' EXIT
now() { TZ=America/Toronto date '+%H:%M EST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
state() { echo "$(ls $R/out/$LABEL/*.json 2>/dev/null | grep -c . || true) clips kept under $LABEL"; }
ran() { sort -u $D/$N.$A.ran 2>/dev/null | grep -c . || true; }
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE "$FAULTS" "$L"; then grep -aE "$FAULTS" "$L" | head -3; return 0; fi
  return 1
}
running_id() { tt-device-mcp status 2>/dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } r && $1 ~ /^[0-9]+$/ { print $1; exit }'; }
place() { tt-device-mcp status 2>/dev/null | awk -v id="$1" '/^QUEUED/ { q = 1; next } /^RECENT/ { q = 0 } q && $2 == id { print $1; f = 1; exit } END { if (!f) print "0 (running or ended)" }'; }
submit() {  # the submit script, and a note the moment the broker has the job
  local out rc=0 id why
  out=$($D/blx04-submit.sh "$1" 2>&1) || rc=$?
  printf '%s\n' "$out"
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  if [ -n "$id" ]; then
    : > $D/$N.refused
    ttp note "LINE: task #1581: blx04 job $id ($LABEL on ltx-rt commit ${SHA:0:12}; plan $PLAN) submitted $(now), place $(place "$id") in line, 600 s preemptable" >> $D/$N.log 2>&1 || true
  else
    # refused or made to wait: the exact reason in a note at once, each new reason once
    why=$(printf '%s\n' "$out" | grep -v '^$' | tail -3 | tr '\n' ' ' | cut -c1-500)
    if [ "$why" != "$(cat $D/$N.refused 2>/dev/null)" ]; then
      printf '%s' "$why" > $D/$N.refused
      ttp note "task #1581: submit of the $LABEL job refused or waiting $(now) (rc $rc): $why; the chain retries every 60 s" >> $D/$N.log 2>&1 || true
    fi
  fi
  return $rc
}

arm() {
  local k=0 spec=$D/spec-$A.txt t started rc L hold n new ev why
  printf 'ID=flash-t1581-%s\nTASK=t1581\nCONFIG=flash-t1581-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1581.sh %s %s 570 %s %s\n' \
    $A $LABEL $R $P/t636/env636.yaml $D $SHA $LABEL "$PLAN" "$OPT" > $spec.tmp && mv $spec.tmp $spec
  while :; do
    [ "$(ran)" -lt "$MAXJOBS" ] || { say "job cap $MAXJOBS reached: $(state)"; FAIL=16; break; }
    CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0; t=0
    while [ $t -lt 30 ]; do  # one job that starts; a cancel or an expiry in the queue is no try
      t=$((t + 1)); k=$((k + 1))
      bash $D/run1581.sh $SHA $LABEL check "$PLAN" "$OPT" >> $D/$N.log 2>&1 || { say "$A.$k input check failed (nothing submitted): $(tail -1 $D/$N.log)"; FAIL=13; return 0; }
      rc=0; chain_job $A.$k submit $spec < /dev/null || rc=$?
      L=; [ -z "$CHAIN_JOB_ID" ] || L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
      if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
        hold=$(running_id); n=0
        say "$A.$k job=$CHAIN_JOB_ID cancelled in the queue (no try); waits for job ${hold:-none} to end"
        while [ -n "$hold" ] && [ "$(running_id)" = "$hold" ] && [ $n -lt 90 ]; do n=$((n + 1)); sleep 60; done
        continue
      fi
      if [ "$CHAIN_JOB_STATUS" = expired ]; then say "$A.$k job=$CHAIN_JOB_ID expired in the queue with a host reboot (no try)"; continue; fi
      # ended with no line of our run script in its log and no device fault: it never started (dropped from the line).
      # The broker log prefixes each line of ours with "[HH:MM:SS] [stdout] ".
      if [ "$CHAIN_JOB_EXIT" != 0 ] && [ -n "$CHAIN_JOB_ID" ] && [ $nostart -lt 3 ] && ! { [ -n "$L" ] && grep -aqE "(^|\\] )(LABEL=|T1205)|$FAULTS" "$L"; }; then
        nostart=$((nostart + 1))
        say "$A.$k job=$CHAIN_JOB_ID ended ${CHAIN_JOB_STATUS:-unknown} before our script ran (dropped from the line; no try, $nostart of 3)"
        sleep 120; continue
      fi
      started=1; break
    done
    [ $started = 1 ] || { say "no job started in $t submits"; FAIL=12; break; }
    [ -n "$CHAIN_JOB_ID" ] || { say "$A.$k: no job id (rc=$rc): arm stops"; FAIL=12; break; }
    new=1; grep -qx "$CHAIN_JOB_ID" $D/$N.$A.ran 2>/dev/null && new=0
    echo "$CHAIN_JOB_ID" >> $D/$N.$A.ran
    if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 5 || echo 60)); then
      printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
      say "device fault after our job $CHAIN_JOB_ID: chain stopped, no retry"
      FAIL=99; return 0
    fi
    why=; [ ! -s $R/out/$LABEL/stopped ] || why=" ($(head -c 300 $R/out/$LABEL/stopped | tr '\n' ' '))"
    if [ $new = 1 ]; then
      say "$A.$k job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04: $(state)$why"
      ttp note "task #1581: blx04 job $CHAIN_JOB_ID ($LABEL) ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): $(state)$why" >> $D/$N.log 2>&1 || true
    fi
    ttp progress report result --key "$A.$k" "blx04 job $CHAIN_JOB_ID ($LABEL) exit $CHAIN_JOB_EXIT: $(state)" >> $D/$N.log 2>&1 || true
    if [ "$CHAIN_JOB_EXIT" = 0 ]; then FAIL=0; break; fi
    if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; then
      FAIL=7; say "job $CHAIN_JOB_ID ended by a preempt or a kill (status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT): retried once if a job is left"
      [ $new = 0 ] || sleep 120  # users go first: the next job waits its turn
      continue
    fi
    if [ "$CHAIN_JOB_EXIT" = 7 ]; then FAIL=7; say "job $CHAIN_JOB_ID kept part of its plan by its own time budget: no second job, the kept clips are read"; break; fi
    FAIL=1; say "job $CHAIN_JOB_ID ended ${CHAIN_JOB_EXIT:-unsubmitted}: the arm stops, no retry"; break
  done
  say "arm done fail=$FAIL jobs=$(ran): $(state)"
}

n=0; HELD=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; FAIL=11; HELD=1; break; }
  sleep 120; done
[ $HELD = 1 ] || arm
T=$R/RESULT.txt.tmp
{ echo "CHAIN 1581 (ltx-rt commit $SHA, label $LABEL, plan $PLAN)"; cat $D/$N.results 2>/dev/null
  echo "chain fail=$FAIL (0 = the plan is kept) $(now)"; echo "CHAIN1581 DONE"; } > $T
mv $T $R/RESULT.txt
ENDED=1
say "chain done fail=$FAIL"
