#!/bin/bash
# chain1511a.sh [commit, default 59c3debd2a7d]
# Task 1511's dump chain, cut down from t1488/chain1488d.sh: ONE blx04 job (600 s, preemptable) through chain_job:
#   dump   <commit> flashondump   Flash dense 10 s first + last, 1344x768, 6 forwards, seed 44 (ex4s-n243-f6-e-s44),
#                                 once, with the driver's dump hook on: Q, K, V and the output of the dense ring
#                                 attention op at forwards 1 and 4, blocks first / middle / last, under
#                                 /home/smarton/fasth3/data/t1511/dump (see run1511.sh and drive_flash1511.py)
# At most 2 jobs: a preempt, a kill or a job stopped by the clock (exit 7) is followed by one more job, which renders
# the clip again from the start; a failed test (exit 6) is not retried. A device fault in our job's broker log stops
# the chain. State, log and results are kept beside this script (chain1511a.state / .log / .results / .done).
# It ends by writing /home/smarton/fasth3/data/t1511/RESULT.txt, whose last line is `CHAIN1511A DONE`.
#   ttp detach chain1511a --idle-ok "waits on the blx04 broker" -- bash <this folder>/chain1511a.sh
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1511; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain1511a; MAXJOBS=2; A=dump; LABEL=flashondump; PLAN=ex4s-n243-f6-e-s44; OPT=-; X=
# second argument 15: the 15 s cell, with its own state, label, dump folder and result file
[ "${2:-10}" != 15 ] || { X=15; N=chain1511b; LABEL=flashondump15; PLAN=ex4s-n362-f6-e-s44; }
SHA=$(cat $R/tree-$(echo "${1:-59c3debd2a7d}" | cut -c1-12)/COMMIT 2>/dev/null)
[ -n "$SHA" ] || { echo "$N: no tree copy of ${1:-59c3debd2a7d} under $R: run prep1511.sh <commit> first"; exit 3; }
# One driver: a second call finds the first, waits for it to end and keeps its result: never two on one state file.
PIDF=$D/$N.pid; other=$(cat $PIDF 2>/dev/null || true)
if [ -n "$other" ] && [ "$other" != $$ ] && tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1511a.sh"; then
  echo "$N: driver $other already runs; waiting for it $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.log
  while tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1511a.sh"; do sleep 20; done
  exit 0
fi
echo $$ > $PIDF
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; mv -f "$M" "$M.old" 2>/dev/null || true
rm -f $R/RESULT$X.txt
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1
FAIL=0; nostart=0; FAULTS='fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl'
# A driver ended from outside (a reboot, a kill) before its last line leaves 75, never a clean 0.
ENDED=0; trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; [ $rc != 0 ] || [ $ENDED = 1 ] || rc=75; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
state() { echo "$(ls -d $R/dump$X/f[0-9]*_b[0-9]* 2>/dev/null | grep -vc '\.tmp$' || true) dumps, DONE.json $([ -e $R/dump$X/DONE.json ] && echo there || echo missing), clip $([ -e $R/out/$LABEL/done ] && echo kept || echo 'not kept')"; }
ran() { sort -u $D/$N.$A.ran 2>/dev/null | grep -c . || true; }
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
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
    ttp note "LINE: task #1511 $A: blx04 job $id ($LABEL on ${SHA:0:12}; plan $PLAN; dump hook on) submitted $(now), place $(place "$id") in line, 600 s preemptable" >> $D/$N.log 2>&1 || true
  else
    # refused or made to wait: the exact reason in a note at once, each new reason once
    why=$(printf '%s\n' "$out" | grep -v '^$' | tail -3 | tr '\n' ' ' | cut -c1-500)
    if [ "$why" != "$(cat $D/$N.refused 2>/dev/null)" ]; then
      printf '%s' "$why" > $D/$N.refused
      ttp note "task #1511 $A: submit of the $LABEL job refused or waiting $(now) (rc $rc): $why; the chain retries every 60 s" >> $D/$N.log 2>&1 || true
    fi
  fi
  return $rc
}

n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; FAIL=11; break; }
  sleep 120; done
k=0; spec=$D/spec-$A.txt
if [ $FAIL = 0 ]; then
  printf 'ID=flash-t1511-%s\nTASK=t1511\nCONFIG=flash-t1511-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1511.sh %s %s 570 %s %s\n' \
    $A $LABEL $R $P/t636/env636.yaml $D $SHA $LABEL "$PLAN" "$OPT" > $spec.tmp && mv $spec.tmp $spec
fi
while [ $FAIL = 0 ]; do
  [ "$(ran)" -lt "$MAXJOBS" ] || { say "job cap $MAXJOBS reached: $(state)"; FAIL=16; break; }
  CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0; t=0
  while [ $t -lt 30 ]; do  # one job that starts; a cancel or an expiry in the queue is no try
    t=$((t + 1)); k=$((k + 1))
    bash $D/run1511.sh $SHA $LABEL check "$PLAN" "$OPT" >> $D/$N.log 2>&1 || { say "$A.$k input check failed (nothing submitted): $(tail -1 $D/$N.log)"; FAIL=13; break 2; }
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
  [ $started = 1 ] || { say "$A: no job started in $t submits"; FAIL=12; break; }
  [ -n "$CHAIN_JOB_ID" ] || { say "$A.$k: no job id (rc=$rc): chain stops"; FAIL=12; break; }
  new=1; grep -qx "$CHAIN_JOB_ID" $D/$N.$A.ran 2>/dev/null && new=0
  echo "$CHAIN_JOB_ID" >> $D/$N.$A.ran
  if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 5 || echo 60)); then
    printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
    say "device fault after our job $CHAIN_JOB_ID: chain stopped, no retry"
    FAIL=99; break
  fi
  why=; [ ! -s $R/out/$LABEL/stopped ] || why=" ($(head -c 300 $R/out/$LABEL/stopped | tr '\n' ' '))"
  if [ $new = 1 ]; then
    say "$A.$k job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04: $(state)$why"
    ttp note "task #1511 $A: blx04 job $CHAIN_JOB_ID ($LABEL) ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): $(state)$why" >> $D/$N.log 2>&1 || true
  fi
  ttp progress report result --key "$A.$k" "blx04 job $CHAIN_JOB_ID ($LABEL) exit $CHAIN_JOB_EXIT: $(state)" >> $D/$N.log 2>&1 || true
  [ "$CHAIN_JOB_EXIT" != 0 ] || break
  if [ "$CHAIN_JOB_EXIT" = 7 ] || [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; then
    say "job $CHAIN_JOB_ID did not keep all dumps (status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT): one more job if one is left"
    [ $new = 0 ] || sleep 120  # users go first: the next job waits its turn
    continue
  fi
  FAIL=1; say "job $CHAIN_JOB_ID ended ${CHAIN_JOB_EXIT:-unsubmitted}: chain stops, no retry"; break
done
# exit 0 is believed only with the driver's own word: DONE.json says every dump is kept
if [ $FAIL = 0 ] && ! grep -q '"complete": true' $R/dump$X/DONE.json 2>/dev/null; then say "the job ended 0 but $R/dump$X/DONE.json does not say complete"; FAIL=18; fi
T=$R/RESULT$X.txt.tmp
{ echo "CHAIN 1511A ($SHA): Flash dense 10 s first + last ($PLAN), Q/K/V dump of the dense ring attention op"; cat $D/$N.results 2>/dev/null
  echo "dump folder $R/dump$X: $(ls $R/dump$X 2>/dev/null | tr '\n' ' ')"
  echo "chain fail=$FAIL (0 = every dump is kept) jobs=$(ran) $(now)"; echo "CHAIN1511A DONE"; } > $T
mv $T $R/RESULT$X.txt
ENDED=1
say "chain done fail=$FAIL jobs=$(ran): $(state)"
