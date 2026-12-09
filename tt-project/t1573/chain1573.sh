#!/bin/bash
# chain1573.sh <head H>
# Task 1573's device chain, from t1560/chain1560.sh (same loop: chain_job, state file t1573/chain1573.state so a
# relaunch adopts a running job, 600 s preemptable jobs, one in the line at a time). HyperFlow Flash, 15 s, first
# keyframe (hedgehog ex4), 1344x768, 6 forwards, dense; one job an arm, one model load a job, the same plan in each
# (one untimed clip, then seeds 44, 42, 43); the arms differ by environment only (run1573.sh):
#    1a  H  flashoff-f1a  MINIMAX_H3_AGMM_TABLE_FLOOR=0                            bucket 111616
#    1b  H  flashld-f1b   MINIMAX_H3_AGMM_TABLE_FLOOR=0 T1488_LADDER=111360        bucket 111360 (round 1 only: ran on
#        head fdc8e7f34cea, no gain, results under r1-fdc8/ and out/fdc8-*; round 2 on the rebased head runs 1a, 1c, 1d)
#    1c  H  flashon-f1c   the head as it is                                        bucket 111360
#    1d  H  flashld-f1d   MINIMAX_H3_AGMM_TABLE_FLOOR=0 T1488_LADDER=111872        bucket 111872 (the spread arm)
# An arm that ran another bucket is invalid: the chain says so and stops. A failed job: its last 20 log lines and its
# first error line go into the result file and the chain stops. Then, CPU only (fasth3-cpu, one process at a time):
# time1573.py (checks, the timing tables, fasth3-reconcile, the rule's gain lines), qual1573.sh (the picture rows of
# 1d, 1b and 1c against 1a), vb1573.py with fasth3-score --list (no route option; exit 75 is "VBench pending").
# It lands and pushes nothing and does not run the byte job (bytes1573.py, see README.md).
# Writes t1573/RESULT-1573.txt (last line `CHAIN1573 DONE`) and t1573/chain1573.done (first line: the exit code).
#   ttp detach chain1573 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1573/chain1573.sh <H>
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1573; P=/home/smarton/fasth3/tt-metal/tt-project
# blx04 is the last resort (correction #4346): device-lint refuses a submit without this line (coordinator update, 00:30 EST 12-09).
export FASTH3_BLX04_REASON="FastH3's dev box in turn, one job at a time, while exabox takes no job and no yyz2 lane is READY; arms 1a and 1b of this comparison were measured on blx04."
N=chain1573; MAXJOBS=3; CAP=${CHAIN1573_CAP:-20}; OPT=-; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
HEAD=$(cat $R/tree-$(echo "${1:?head commit}" | cut -c1-12)/COMMIT 2>/dev/null)
[ -n "$HEAD" ] || { echo "chain1573: no tree copy of $1 under $R (git archive of the head, with its COMMIT file)"; exit 3; }
[ -e $R/jit ] && [ -e $R/jit.copied ] || { echo "chain1573: no kernel cache $R/jit (with $R/jit.copied)"; exit 3; }
TOK=ex4s-n362-f6-a; PLAN4=w$TOK-s44,$TOK-s44,$TOK-s42,$TOK-s43
BASE=flashoff-f1a; POST=$R/post-1573; PAIRS=$R/out/pairs-1573
export T1573_ARMS=${T1573_ARMS:-1a:flashoff-f1a:111616,1c:flashon-f1c:111360,1d:flashld-f1d:111872}  # time1573.py, vb1573.py
# One driver: a second call finds the first, waits for it to end and keeps its result: never two on one state file.
PIDF=$D/$N.pid; other=$(cat $PIDF 2>/dev/null || true)
if [ -n "$other" ] && [ "$other" != $$ ] && tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1573.sh "; then
  echo "$N: driver $other already runs; waiting for it $(TZ=America/Toronto date '+%H:%M EST')" >> $D/$N.log
  while tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1573.sh "; do sleep 20; done
  exit 0
fi
echo $$ > $PIDF
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; mv -f "$M" "$M.old" 2>/dev/null || true
# One submit a chain_job call (CHAIN_SUBMIT_TRIES=1): arm() below decides what a refused submit means.
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=4
FAIL=0; STOP=0; nostart=0; GAIN="no gain line yet"; FAULTS='fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl'
# A driver ended from outside (a reboot, a kill) before its last line leaves 75, never a clean 0.
ENDED=0; trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; [ $rc != 0 ] || [ $ENDED = 1 ] || rc=75; printf "%s\n%s\n" "$rc" "$GAIN" > "$M"' EXIT
now() { TZ=America/Toronto date '+%H:%M EST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
# A lane with its READY marker (harness/bin/fasth3-lanes.txt: alias, lock name, folder): its alias, else nothing.
lane_ready() {
  local a l f
  while read -r a l f; do
    case $a in ''|\#*) continue ;; esac
    if timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=8 "$a" "test -e $f/READY" < /dev/null 2> /dev/null; then echo "$a"; return 0; fi
  done < $P/harness/bin/fasth3-lanes.txt
  return 1
}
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
    ttp note "LINE: task #1573 $A: blx04 job $id ($LABEL on $TREE ${SHA:0:12}; plan $PLAN; optional $OPT) submitted $(now), place $(place "$id") in line, 600 s preemptable; ahead of it: $(ahead "$id")" >> $D/$N.log 2>&1 || true
  else
    # refused or made to wait: the exact reason in a note at once, each new reason once
    why=$(printf '%s\n' "$out" | grep -v '^$' | tail -3 | tr '\n' ' ' | cut -c1-500)
    if [ "$why" != "$(cat $D/$N.refused 2>/dev/null)" ]; then
      printf '%s' "$why" > $D/$N.refused
      ttp note "task #1573 $A: submit of the $LABEL job refused or waiting $(now) (rc $rc): $why; the chain retries every 5 min" >> $D/$N.log 2>&1 || true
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

# failsave <job id>: a failed job's first error line and its last 20 log lines, kept for the result file
failsave() {
  local L=; [ -z "$1" ] || L=$(ls -t /var/log/tt-device-broker/*_"$1".log 2>/dev/null | head -1)
  [ -n "$L" ] || L=$R/out/$LABEL/run.log
  ! grep -qs "^FAILED JOB ${1:-none} (arm $A," $D/$N.failure || return 0
  { echo "FAILED JOB ${1:-none} (arm $A, $LABEL), log $L"
    echo "first error line: $(grep -a -m1 -E 'error|Error|FAILED|Traceback|refus' "$L" 2>/dev/null | cut -c1-400)"
    echo "last 20 lines:"; tail -n 20 "$L" 2>/dev/null | cut -c1-400; } >> $D/$N.failure
}
# first_note: once, when 1a and 1c each have their timed seed-44 clip (the marker $N.first keeps it to one note).
# 0 the note is out (or another call is writing it), 1 the clips are not there yet, 2 the read failed (tried again).
first_note() {
  local v
  [ -e $R/out/$BASE/$BASE-$TOK-s44.json ] && [ -e $R/out/flashon-f1c/flashon-f1c-$TOK-s44.json ] || return 1
  ( set -o noclobber; : > $D/$N.first ) 2>/dev/null || return 0
  local rc=0  # two small records read at nice 19, no CPU lock: the note does not wait behind a long batch
  v=$(T1526_ROOT=$R PYTHONDONTWRITEBYTECODE=1 nice -n 19 $PY -I $D/time1573.py first 2>> $D/$N.log) || rc=$?
  case $rc in
    0) ;;
    4) echo "FIRST: no note: $v" > $D/$N.first; say "FIRST: no note: $v"; return 0 ;;
    *) rm -f $D/$N.first; return 2 ;;
  esac
  set -- $v
  echo "FIRST: 1c $1 s a call against 1a $2 s on seed 44" > $D/$N.first
  ttp note "FIRST: 1c $1 s a call against 1a $2 s on seed 44 (task 1573, 15 s first keyframe, rung 111360 with the floor against 111616 floor off, head $HEAD)" >> $D/$N.log 2>&1 || true
  say "FIRST: 1c $1 s a call against 1a $2 s on seed 44"
}
# bucket_of <label>: the buckets the arm's log names
bucket_of() { grep -ao 'packed sequence [0-9]* -> bucket [0-9]*' $R/out/$1/run.log 2>/dev/null | awk '{ print $NF }' | sort -u | paste -sd, -; }
# arm <name> <commit> <label> <plan> <what>: task 1488's loop for one arm. Sets AFAIL (0 the plan is kept).
arm() {
  A=$1; SHA=$2; LABEL=$3; PLAN=$4; TREE=$5; AFAIL=0
  local k=0 spec=$D/spec-$A.txt t started rc L hold n new ev why src refused=0
  printf 'ID=flash-t1573-%s\nTASK=t1573\nCONFIG=flash-t1573-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1573.sh %s %s 570 %s %s\n' \
    $A $LABEL $R $P/t636/env636.yaml $D $SHA $LABEL "$PLAN" "$OPT" > $spec.tmp && mv $spec.tmp $spec
  while :; do
    [ "$(ran)" -lt "$MAXJOBS" ] || { say "job cap $MAXJOBS of $A reached: $(state)"; AFAIL=16; break; }
    [ "$(ran_all)" -lt "$CAP" ] || { say "job cap $CAP of the chain reached: $(state)"; AFAIL=17; break; }
    CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0; t=0
    while [ $t -lt 30 ]; do  # one job that starts; a cancel or an expiry in the queue is no try
      # order o634 (01:10 EST 12-09): blx04 takes a job of ours only when it can run nowhere else. A lane that is READY
      # ends the chain here (exit 75, the lane's name in $N.lane); the arms left are then run on that lane.
      if ln=$(lane_ready); then echo "$ln" > $D/$N.lane; say "$A: lane $ln is READY: nothing more of this chain goes to blx04; the arms left move to the lane"; exit 75; fi
      t=$((t + 1)); k=$((k + 1))
      bash $D/run1573.sh $SHA $LABEL check "$PLAN" "$OPT" >> $D/$N.log 2>&1 || { say "$A.$k input check failed (nothing submitted): $(tail -1 $D/$N.log)"; AFAIL=13; return 0; }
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
        t=$((t - 1)); k=$((k - 1)); sleep 300; continue  # 5 min: tasks 1577, 1584 and 1586 go first (same update)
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
      ttp note "task #1573 $A: blx04 job $CHAIN_JOB_ID ($LABEL) ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): $(state)$why" >> $D/$N.log 2>&1 || true
    fi
    ttp progress report result --key "$A.$k" "blx04 job $CHAIN_JOB_ID ($LABEL) exit $CHAIN_JOB_EXIT: $(state)" >> $D/$N.log 2>&1 || true
    [ "$CHAIN_JOB_EXIT" != 0 ] || break
    if [ "$CHAIN_JOB_EXIT" = 7 ]; then say "job $CHAIN_JOB_ID kept part of its plan: one more job renders the rest if a job is left"; continue; fi
    if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; then
      say "job $CHAIN_JOB_ID ended by a preempt or a kill (status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT): retried if a job is left"
      [ $new = 0 ] || sleep 120  # users go first: the next job waits its turn
      continue
    fi
    AFAIL=1; failsave "$CHAIN_JOB_ID"; say "job $CHAIN_JOB_ID ended ${CHAIN_JOB_EXIT:-unsubmitted}: arm $A stops, no retry; its log lines are in the result file"; break
  done
  say "arm $A done fail=$AFAIL jobs=$(ran): $(state)"
}
# cpu <file> <command...>: one model-free read through fasth3-cpu; its print goes to <file>, its errors to the chain's log.
cpu() { local o=$1; shift; T1526_ROOT=$R T1573_POST=$POST QUAL_PAIRS=$PAIRS PYTHONDONTWRITEBYTECODE=1 $P/harness/bin/fasth3-cpu "$@" > $o 2>> $D/$N.log; }

SUMMARY=
# arms <table on fd 3>: the arms in order; a failed arm or a wrong bucket stops the chain, the rest is marked not-run.
arms() {
  local a sha label want plan what got n
  while read -r a sha label want plan what <&3; do
    [ $STOP = 0 ] || { SUMMARY="$SUMMARY $a=not-run"; continue; }
    arm $a $sha $label $plan "$what"
    SUMMARY="$SUMMARY $a=$AFAIL"
    [ $AFAIL = 0 ] || { failsave "$(tail -n 1 $D/$N.$a.ran 2>/dev/null)"; FAIL=$AFAIL; STOP=1; continue; }
    got=$(bucket_of $label)
    if [ "$got" != "$want" ]; then
      say "INVALID: arm $a ($label) ran bucket ${got:-none in its log}, not $want: the measurement is invalid, the chain stops"
      ttp note "task #1573 INVALID: arm $a ($label) ran bucket ${got:-none}, not $want; the chain stops $(now)" >> $D/$N.log 2>&1 || true
      FAIL=4; STOP=1; continue
    fi
    say "arm $a ($label): bucket $got as wanted"
    first_note || true
  done
  n=0; while [ -e $D/$N.first ] && [ ! -s $D/$N.first ] && [ $n -lt 30 ]; do sleep 1; n=$((n + 1)); done  # a note being written
  [ -s $D/$N.first ] || [ ! -e $R/out/flashon-f1c/flashon-f1c-$TOK-s44.json ] || say "FIRST: not read (time1573.py first failed; see $N.log)"
}
# the FIRST note as soon as both clips are there (1b's job is still running then); ends with the chain or the note
( f=0; while [ -d /proc/$$ ] && [ ! -s $D/$N.first ] && [ $f -lt 5 ]; do r=0; first_note || r=$?; [ $r != 2 ] || f=$((f + 1)); sleep 10; done ) > /dev/null 2>&1 &
arms 3<<EOF
1a $HEAD $BASE 111616 $PLAN4 Flash 15 s first keyframe, rung 111616, the floor off
1c $HEAD flashon-f1c 111360 $PLAN4 Flash 15 s first keyframe, the head as it is (rung 111360 with the floor)
1d $HEAD flashld-f1d 111872 $PLAN4 Flash 15 s first keyframe, rung 111872, the floor off (the spread arm)
EOF
mkdir -p $POST $PAIRS
VB="not run"; TRAN=0; QRAN=0
if [ $STOP = 0 ] && [ $FAIL = 0 ]; then
  # 1 checks, timing tables, reconcile, gain lines
  TRAN=1; trc=0; cpu $POST/TIMING-1573.txt $PY -I $D/time1573.py report || trc=$?
  GAIN=$(grep '^GAIN [0-9]' $POST/TIMING-1573.txt 2>/dev/null | cut -c1-200 | paste -sd';' -); [ -n "$GAIN" ] || GAIN="no gain line (time1573.py exit $trc)"
  say "timing: time1573.py exit $trc; $GAIN"
  case $trc in
    0) ;;
    4) say "INVALID: an arm's clip records name another bucket than its own: no picture rows"; FAIL=4; STOP=1 ;;
    5) say "INVALID: the arms did not start from the same noise: no picture rows"; FAIL=5; STOP=1 ;;
    *) say "timing read failed (exit $trc): no picture rows"; FAIL=18; STOP=1 ;;
  esac
fi
if [ $STOP = 0 ]; then
  # 2 picture rows against 1a: the spread arm first, so its spread stands beside the rows of 1b and 1c
  QRAN=1
  for pair in "1d flashld-f1d -" "1c flashon-f1c flashld-f1d"; do
    set -- $pair; qrc=0
    QUAL_LEFT="1a $BASE" QUAL_RIGHT="$1 $2" T1526_ROOT=$R QUAL_PAIRS=$PAIRS $P/harness/bin/fasth3-cpu bash $D/qual1573.sh $2 $BASE $3 >> $D/$N.log 2>&1 || qrc=$?
    say "picture rows $1 against 1a: qual1573.sh exit $qrc ($PAIRS/QUAL-1573-$2-vs-$BASE.txt)"
    [ $qrc = 0 ] || FAIL=19
  done
  # 3 VBench: the list over the 12 timed clips; no route option. Exit 75 (route none) is "pending", the chain goes on.
  cpu $POST/vb-list.txt $PY -I $D/vb1573.py list $POST/vb1573.list || true
  vrc=0; $P/harness/bin/fasth3-score --list $POST/vb1573.list >> $D/$N.log 2>&1 || vrc=$?
  case $vrc in 0) VB="scored" ;; 75) VB="VBench pending (fasth3-score exit 75: no scoring route took the rows)" ;; *) VB="VBench pending (fasth3-score exit $vrc)" ;; esac
  say "vbench: $VB"
  cpu $POST/VBENCH-1573.txt $PY -I $D/vb1573.py table || true
fi
T=$D/RESULT-1573.txt.tmp
{ echo "CHAIN1573 (head $HEAD): HyperFlow Flash 15 s first keyframe, rung 111360 with and without the block-table floor"
  echo "jobs (id, status, exit):"; cat $D/$N.results 2>/dev/null
  echo "arms (0 = the plan is kept):$SUMMARY; chain fail=$FAIL $(now)"
  [ ! -s $D/$N.failure ] || { echo; cat $D/$N.failure; }
  [ ! -e $D/$N.safety_stop ] || { echo "safety stop:"; cat $D/$N.safety_stop; }
  echo; if [ $TRAN = 1 ] && [ -s $POST/TIMING-1573.txt ]; then cat $POST/TIMING-1573.txt; else echo "TIMING-1573: not run"; fi
  for l in flashon-f1c flashld-f1d; do
    echo; if [ $QRAN = 1 ] && [ -s $PAIRS/QUAL-1573-$l-vs-$BASE.txt ]; then cat $PAIRS/QUAL-1573-$l-vs-$BASE.txt; else echo "QUAL-1573 $l against $BASE: not run"; fi
  done
  echo; echo "VBENCH: $VB"; [ $QRAN = 0 ] || cat $POST/vb-list.txt $POST/VBENCH-1573.txt 2>/dev/null
  echo; echo "UNCHANGED (bytes1573.py): not run by the chain; only for a head whose arm gains and holds (README.md)"
  echo "CHAIN1573 DONE"; } > $T
mv $T $D/RESULT-1573.txt
ENDED=1
say "chain done fail=$FAIL:$SUMMARY"
