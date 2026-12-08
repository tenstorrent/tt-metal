#!/bin/bash
# chain1526.sh <head commit H> <base commit B>
# Task 1526's chain, from t1488/chain1488c.sh (jobs, resume, adoption after a reboot, the device-fault stop) and
# chain1488f.sh (a model-free gate between arms): Flash's own rung 109568 for the 15 s request from text alone at
# 1344x768, 6 forwards. ONE arm per blx04 broker job (600 s, preemptable, budget 570), one job in the line at a time:
#    1 off-mo   H flashoff-mo   15 s text mo: 1 warm clip (s44) + 3 timed (s44, s42, s43), floor off (bucket 111616)
#    2 on-mo    H flashon-mo    the same plan, served keys alone (bucket 109568)
#    3 off-sc1  H flashoff-sc1  15 s text sc1: 1 warm clip (s43) + 3 timed (s43, s44, s45), floor off
#    4 on-sc1   H flashon-sc1   the same plan, served keys alone
#    GATE  gain1526.py -> /home/smarton/fasth3/data/t1526/GAIN.txt; on `GAIN MISS` the chain stops here
#    5 ld-mo    H flashld-mo    the mo plan, floor off and rung 110592 added by the driver (DENSE2, bucket 110592)
#    6 ld-sc1   H flashld-sc1   the sc1 plan, the same
#    7 u15      H flashon-u15   seed 44, ex4: 15 s first keyframe, 15 s first + last (byte checks, no warm clip)
#    8 u10      H flashon-u10   seed 44: 10 s first + last (ex4), 10 s text (mo), 5 s text (mo)
#    9 b15      B flashon-b15   as job 7 plus 15 s text mo seed 44
#   10 b10      B flashon-b10   as job 8
#    BYTES post1526.py bytes -> /home/smarton/fasth3/data/t1526/BYTES.txt
# Each job goes through chain_job (state file t1526/chain1526.state): a relaunch adopts the jobs already submitted.
# A job that ends 7 (stopped by the clock, a preempt or a signal with part of its plan kept) is submitted again and
# renders the rest, at most MAXJOBS jobs an arm and CAP jobs in the chain. A refused submit with rc 75 (blx04 held
# for users, a window, the lock's rank, disk) is no failed job and no try: the chain waits (sleep 60, probe
# harness/bin/fasth3-blx04-users-first) and submits again, for as long as it takes.
# It needs the tree copies (mktree1526.sh <commit>) and the kernel cache /home/smarton/fasth3/data/t1526/jit.
# It ends by writing /home/smarton/fasth3/data/t1526/RESULT.txt, whose last line is `CHAIN1526 DONE` (also on a stop);
# the done marker t1526/chain1526.done holds the exit code and, on a second line, the gate's verdict.
#   ttp detach chain1526 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1526/chain1526.sh <H> <B>
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1526; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain1526; MAXJOBS=3; CAP=${CHAIN1526_CAP:-20}; OPT=-; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
HEAD=$(cat $R/tree-$(echo "${1:?head commit}" | cut -c1-12)/COMMIT 2>/dev/null); BASE=$(cat $R/tree-$(echo "${2:?base commit}" | cut -c1-12)/COMMIT 2>/dev/null)
[ -n "$HEAD" ] && [ -n "$BASE" ] || { echo "chain1526: no tree copy of $1 or of $2 under $R: run mktree1526.sh <commit> first"; exit 3; }
[ -e $R/jit ] && [ -e $R/jit.copied ] || { echo "chain1526: no kernel cache $R/jit (with $R/jit.copied)"; exit 3; }
MO=wmos-n362-f6-t-s44,mos-n362-f6-t-s44,mos-n362-f6-t-s42,mos-n362-f6-t-s43
SC=wsc1s-n362-f6-t-s43,sc1s-n362-f6-t-s43,sc1s-n362-f6-t-s44,sc1s-n362-f6-t-s45
U15=ex4s-n362-f6-a-s44,ex4s-n362-f6-e-s44
U10=ex4s-n243-f6-e-s44,mos-n243-f6-t-s44,mos-n124-f6-t-s44
B15=$U15,mos-n362-f6-t-s44
# One driver: a second call finds the first, waits for it to end and keeps its result: never two on one state file.
PIDF=$D/$N.pid; other=$(cat $PIDF 2>/dev/null || true)
if [ -n "$other" ] && [ "$other" != $$ ] && tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1526.sh "; then
  echo "$N: driver $other already runs; waiting for it $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.log
  while tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1526.sh "; do sleep 20; done
  exit 0
fi
echo $$ > $PIDF
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; mv -f "$M" "$M.old" 2>/dev/null || true
rm -f $R/RESULT.txt
# One submit a chain_job call (CHAIN_SUBMIT_TRIES=1): arm() below decides what a refused submit means.
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=4
FAIL=0; STOP=0; nostart=0; GAIN="GAIN not-run"; FAULTS='fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl'
# A driver ended from outside (a reboot, a kill) before its last line leaves 75, never a clean 0.
ENDED=0; trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; [ $rc != 0 ] || [ $ENDED = 1 ] || rc=75; printf "%s\n%s\n" "$rc" "$GAIN" > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
state() { echo "$(ls $R/out/$LABEL/*.json 2>/dev/null | grep -c . || true) clips kept under $LABEL"; }
ran() { sort -u $D/$N.$A.ran 2>/dev/null | grep -c . || true; }
ran_all() { cat $D/$N.*.ran 2>/dev/null | sort -u | grep -c . || true; }
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
running_id() { tt-device-mcp status 2>/dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } r && $1 ~ /^[0-9]+$/ { print $1; exit }'; }
place() { tt-device-mcp status 2>/dev/null | awk -v id="$1" '/^QUEUED/ { q = 1; next } /^RECENT/ { q = 0 } q && $2 == id { print $1; f = 1; exit } END { if (!f) print "0 (running or ended)" }'; }
submit() {  # the submit script, and a note the moment the broker has the job; its rc is kept in $N.subrc
  local out rc=0 id why
  out=$($D/blx04-submit.sh "$1" 2>&1) || rc=$?
  echo $rc > $D/$N.subrc
  printf '%s\n' "$out"
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  if [ -n "$id" ]; then
    : > $D/$N.refused
    ttp note "LINE: task #1526 $A: blx04 job $id ($LABEL on $TREE ${SHA:0:12}; plan $PLAN; optional $OPT) submitted $(now), place $(place "$id") in line, 600 s preemptable; ahead of it: $(ahead "$id")" >> $D/$N.log 2>&1 || true
  else
    # refused or made to wait: the exact reason in a note at once, each new reason once
    why=$(printf '%s\n' "$out" | grep -v '^$' | tail -3 | tr '\n' ' ' | cut -c1-500)
    if [ "$why" != "$(cat $D/$N.refused 2>/dev/null)" ]; then
      printf '%s' "$why" > $D/$N.refused
      ttp note "task #1526 $A: submit of the $LABEL job refused or waiting $(now) (rc $rc): $why; the chain retries every 60 s" >> $D/$N.log 2>&1 || true
    fi
  fi
  return $rc
}
ahead() { tt-device-mcp status 2>/dev/null | awk -v id="$1" '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0; q = 1; next } /^RECENT/ { q = 0 } r && $1 ~ /^[0-9]+$/ { s = s " running " $1 " (" cmd($0) ")" } q && $2 ~ /^[0-9]+$/ { if ($2 == id) q = 0; else s = s " queued " $2 " (" cmd($0) ")" } END { print (s == "" ? " nothing" : s) } function cmd(l,   m) { if (match(l, /(quad|sulphur|t[0-9][0-9][0-9]+)/)) return substr(l, RSTART, RLENGTH); return "another job" }'; }
# blx04 held (users first, a window, a paused resource): wait as long as it takes; the probe is read-only.
hold_wait() {
  local n=0 rc
  while :; do  # 75 is the hold; any other answer of the probe goes on to the submit script, which checks again
    rc=0; $P/harness/bin/fasth3-blx04-users-first > /dev/null 2>&1 || rc=$?
    [ $rc = 75 ] || break
    [ $n != 0 ] || echo "$N: $A waits, blx04 is held ($(now)); probe every 60 s" >> $D/$N.log
    n=$((n + 1)); sleep 60
  done
  [ $n = 0 ] || echo "$N: $A: the hold on blx04 is gone after $n probes ($(now))" >> $D/$N.log
}

# arm <name> <commit> <label> <plan> <what>: task 1488's loop for one arm. Sets AFAIL (0 the plan is kept).
arm() {
  A=$1; SHA=$2; LABEL=$3; PLAN=$4; TREE=$5; AFAIL=0
  local k=0 spec=$D/spec-$A.txt t started rc L hold n new ev why src refused=0
  printf 'ID=flash-t1526-%s\nTASK=t1526\nCONFIG=flash-t1526-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1526.sh %s %s 570 %s %s\n' \
    $A $LABEL $R $P/t636/env636.yaml $D $SHA $LABEL "$PLAN" "$OPT" > $spec.tmp && mv $spec.tmp $spec
  while :; do
    [ "$(ran)" -lt "$MAXJOBS" ] || { say "job cap $MAXJOBS of $A reached: $(state)"; AFAIL=16; break; }
    [ "$(ran_all)" -lt "$CAP" ] || { say "job cap $CAP of the chain reached: $(state)"; AFAIL=17; break; }
    CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0; t=0
    while [ $t -lt 30 ]; do  # one job that starts; a cancel or an expiry in the queue is no try
      t=$((t + 1)); k=$((k + 1))
      bash $D/run1526.sh $SHA $LABEL check "$PLAN" "$OPT" >> $D/$N.log 2>&1 || { say "$A.$k input check failed (nothing submitted): $(tail -1 $D/$N.log)"; AFAIL=13; return 0; }
      # a key the state file already holds as a job is adopted or replayed at once; a new submit waits out a hold first
      case $(_chain_last "$A.$k" | cut -f2) in job|end) ;; *) hold_wait ;; esac
      : > $D/$N.subrc
      rc=0; chain_job $A.$k submit $spec < /dev/null || rc=$?
      if [ $rc = 11 ] && [ -z "$CHAIN_JOB_ID" ]; then
        # nothing submitted. rc 75 of the submit: held or made to wait, no failed job and no try, for as long as it
        # takes. Any other refusal (box health, lint): the same key again, 1000 times at most (task 1488's count).
        src=$(cat $D/$N.subrc 2>/dev/null)
        if [ "$src" != 75 ]; then
          refused=$((refused + 1))
          [ $refused -lt 1000 ] || { say "$A.$k: the submit was refused $refused times (last rc ${src:-none}): arm stops"; AFAIL=12; return 0; }
        fi
        t=$((t - 1)); k=$((k - 1)); sleep 60; continue
      fi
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
    [ $started = 1 ] || { say "$A: no job started in $t submits"; AFAIL=12; break; }
    [ -n "$CHAIN_JOB_ID" ] || { say "$A.$k: no job id (rc=$rc): arm stops"; AFAIL=12; break; }
    new=1; grep -qx "$CHAIN_JOB_ID" $D/$N.$A.ran 2>/dev/null && new=0
    echo "$CHAIN_JOB_ID" >> $D/$N.$A.ran
    if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 5 || echo 60)); then
      printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
      say "device fault after our job $CHAIN_JOB_ID: chain stopped, no retry"
      AFAIL=99; STOP=1; return 0
    fi
    why=; [ ! -s $R/out/$LABEL/stopped ] || why=" ($(head -c 300 $R/out/$LABEL/stopped | tr '\n' ' '))"
    if [ $new = 1 ]; then
      say "$A.$k job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04: $(state)$why"
      ttp note "task #1526 $A: blx04 job $CHAIN_JOB_ID ($LABEL) ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): $(state)$why" >> $D/$N.log 2>&1 || true
    fi
    ttp progress report result --key "$A.$k" "blx04 job $CHAIN_JOB_ID ($LABEL) exit $CHAIN_JOB_EXIT: $(state)" >> $D/$N.log 2>&1 || true
    [ "$CHAIN_JOB_EXIT" != 0 ] || break
    if [ "$CHAIN_JOB_EXIT" = 7 ]; then say "job $CHAIN_JOB_ID kept part of its plan: one more job renders the rest if a job is left"; continue; fi
    if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; then
      say "job $CHAIN_JOB_ID ended by a preempt or a kill (status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT): retried if a job is left"
      [ $new = 0 ] || sleep 120  # users go first: the next job waits its turn
      continue
    fi
    AFAIL=1; say "job $CHAIN_JOB_ID ended ${CHAIN_JOB_EXIT:-unsubmitted}: arm $A stops, no retry"; break
  done
  say "arm $A done fail=$AFAIL jobs=$(ran): $(state)"
}
# cpu <script> [mode]: one of the task's model-free reads; its print goes to the chain's log.
cpu() { T1526_ROOT=$R PYTHONDONTWRITEBYTECODE=1 $P/harness/bin/fasth3-cpu $PY "$@" >> $D/$N.log 2>&1; }

SUMMARY=
# arms <table on fd 3>: the arms in order; after a stop the rest is marked not-run.
arms() {
  local a sha label plan what
  while read -r a sha label plan what <&3; do
    [ $STOP = 0 ] || { SUMMARY="$SUMMARY $a=not-run"; continue; }
    arm $a $sha $label $plan "$what"
    SUMMARY="$SUMMARY $a=$AFAIL"; [ $AFAIL = 0 ] || FAIL=$AFAIL
  done
}
arms 3<<EOF
off-mo $HEAD flashoff-mo $MO Flash 15 s text mo at the head, floor off (bucket 111616)
on-mo $HEAD flashon-mo $MO Flash 15 s text mo at the head, served keys (bucket 109568)
off-sc1 $HEAD flashoff-sc1 $SC Flash 15 s text sc1 at the head, floor off (bucket 111616)
on-sc1 $HEAD flashon-sc1 $SC Flash 15 s text sc1 at the head, served keys (bucket 109568)
EOF
# GATE: model-free. A device fault before it leaves it not-run; a MISS (or no verdict line) stops the chain here.
if [ $STOP = 0 ]; then
  rm -f $R/GAIN.txt; cpu $D/gain1526.py || true
  GAIN=$(grep -E '^GAIN (PASS|MISS)$' $R/GAIN.txt 2>/dev/null | tail -1); [ -n "$GAIN" ] || GAIN="GAIN MISS"
  say "gate: $GAIN ($(grep -E '^mean OFF mo' $R/GAIN.txt 2>/dev/null | tail -1))"
  ttp note "task #1526 gate: $GAIN; $(grep -E '^(mean OFF mo|\(a\)|arms valid)' $R/GAIN.txt 2>/dev/null | tr '\n' ';' | cut -c1-500)" >> $D/$N.log 2>&1 || true
  [ "$GAIN" = "GAIN PASS" ] || { STOP=1; say "chain stops at the gate: $GAIN"; }
fi
arms 3<<EOF
ld-mo $HEAD flashld-mo $MO Flash 15 s text mo at the head, floor off and rung 110592 (bucket 110592)
ld-sc1 $HEAD flashld-sc1 $SC Flash 15 s text sc1 at the head, floor off and rung 110592 (bucket 110592)
u15 $HEAD flashon-u15 $U15 Flash 15 s first keyframe and first + last at the head, seed 44
u10 $HEAD flashon-u10 $U10 Flash 10 s first + last, 10 s text and 5 s text at the head, seed 44
b15 $BASE flashon-b15 $B15 Flash 15 s first keyframe, first + last and text at the base, seed 44
b10 $BASE flashon-b10 $U10 Flash 10 s first + last, 10 s text and 5 s text at the base, seed 44
EOF
# BYTES and the DENSE2 rows: model-free, only when the arms after the gate ran.
if [ $STOP = 0 ]; then
  rm -f $R/BYTES.txt $R/DENSE.txt
  cpu $D/gain1526.py dense || true
  cpu $D/post1526.py bytes || true
  say "bytes: $(grep '^BYTES TOTAL' $R/BYTES.txt 2>/dev/null | tail -1)"
fi
T=$R/RESULT.txt.tmp
{ echo "CHAIN1526 (head $HEAD, base $BASE): Flash's own rung 109568 for the 15 s request from text"
  echo "jobs (id, status, exit):"; cat $D/$N.results 2>/dev/null
  echo "arms (0 = the plan is kept):$SUMMARY; chain fail=$FAIL $(now)"
  echo "gate: $GAIN"; cat $R/GAIN.txt 2>/dev/null
  cat $R/DENSE.txt 2>/dev/null
  if [ -e $R/BYTES.txt ]; then cat $R/BYTES.txt; else echo "BYTES: not run (the chain stopped before jobs 7-10)"; fi
  T1526_ROOT=$R PYTHONDONTWRITEBYTECODE=1 $PY $D/post1526.py cost 2>&1
  [ ! -e $D/$N.safety_stop ] || { echo "safety stop:"; cat $D/$N.safety_stop; }
  echo "$GAIN"; echo "CHAIN1526 DONE"; } > $T
mv $T $R/RESULT.txt
ENDED=1
say "chain done fail=$FAIL $GAIN:$SUMMARY"
