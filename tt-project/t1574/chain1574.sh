#!/bin/bash
# chain1574.sh <base B> <head H1> <head H2>
# Task 1574's copy of t1560/chain1560.sh (itself t1526/chain1526c.sh), for Flash's own rungs 73728 (10 s text, H1) and
# 75776 (10 s first keyframe, H2 on H1). Arms as blocks, one model load a job, on the shared build (run1574.sh):
#    b   B   flashon-b1574   2a text + 2d first keyframe as served (76800) + 10 s first + last (seed 44)
#    ld  B   flashld-t1574   2b text 73728 + 2e first keyframe 75776: floor off, the driver's own rungs
#    h1  H1  flashon-h1574t  the same plan at H1: 2c text 73728; first keyframe and first + last unchanged
#    h2  H2  flashon-h1574k  the same plan at H2: 2f first keyframe 75776; text as at H1; first + last unchanged
#    b5, h15, h25  B, H1, H2  flashon-b1574s, -h11574s, -h21574s  5 s text + 5 s first keyframe (seed 44), a process of their own:
#        a 5 s clip after a 10 s one is refused by the vocoder (chain1526b.sh), so the 5 s cells never share a job
#    s   B   flashld-s1574   DENSE2, the spread arm: floor off, rungs 74752 (text) and 76288 (first keyframe)
#    FIRST first1574.py after arm ld: seconds a call of 2b against 2a on seed 44, as a `FIRST:` note
#    BYTES bytes1574.py -> /home/smarton/fasth3/data/t1526/BYTES-1574.txt
# Same loop (chain_job, state file t1574/chain1574.state, 600 s preemptable jobs, one in the line at a time). It
# writes RESULT-1574.txt, last line `CHAIN1574 DONE`.
#   ttp detach chain1574 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1574/chain1574.sh <B> <H1> <H2>
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1526; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain1574; MAXJOBS=3; CAP=${CHAIN1574_CAP:-12}; OPT=-; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
tree() { cat $R/tree-$(echo "$1" | cut -c1-12)/COMMIT 2>/dev/null; }
BASE=$(tree "${1:?base commit}"); H1=$(tree "${2:?head H1}"); H2=$(tree "${3:?head H2}"); HEAD="$BASE $H1 $H2"
[ -n "$BASE" ] && [ -n "$H1" ] && [ -n "$H2" ] || { echo "chain1574: no tree copy of $1, $2 or $3 under $R (mktree1574.sh)"; exit 3; }
[ -e $R/jit ] && [ -e $R/jit.copied ] || { echo "chain1574: no kernel cache $R/jit (with $R/jit.copied)"; exit 3; }
TX=wmos-n243-f6-t-s44,mos-n243-f6-t-s44,mos-n243-f6-t-s42,mos-n243-f6-t-s43
KF=wex4s-n243-f6-a-s44,ex4s-n243-f6-a-s44,ex4s-n243-f6-a-s42,ex4s-n243-f6-a-s43
U=ex4s-n243-f6-e-s44; U5=mos-n124-f6-t-s44,ex4s-n124-f6-a-s44
# One driver: a second call finds the first, waits for it to end and keeps its result: never two on one state file.
PIDF=$D/$N.pid; other=$(cat $PIDF 2>/dev/null || true)
if [ -n "$other" ] && [ "$other" != $$ ] && tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1574.sh "; then
  echo "$N: driver $other already runs; waiting for it $(TZ=America/Toronto date '+%H:%M EST')" >> $D/$N.log
  while tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1574.sh "; do sleep 20; done
  exit 0
fi
echo $$ > $PIDF
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; mv -f "$M" "$M.old" 2>/dev/null || true
# One submit a chain_job call (CHAIN_SUBMIT_TRIES=1): arm() below decides what a refused submit means.
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=4
FAIL=0; STOP=0; nostart=0; GAIN="no gain step in the chain (the results wake reads the clips)"; FAULTS='fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl'
# A driver ended from outside (a reboot, a kill) before its last line leaves 75, never a clean 0.
ENDED=0; trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; [ $rc != 0 ] || [ $ENDED = 1 ] || rc=75; printf "%s\n%s\n" "$rc" "$GAIN" > "$M"' EXIT
now() { TZ=America/Toronto date '+%H:%M EST'; }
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
    ttp note "LINE: task #1574 $A: blx04 job $id ($LABEL on $TREE ${SHA:0:12}; plan $PLAN; optional $OPT) submitted $(now), place $(place "$id") in line, 600 s preemptable; ahead of it: $(ahead "$id")" >> $D/$N.log 2>&1 || true
  else
    # refused or made to wait: the exact reason in a note at once, each new reason once
    why=$(printf '%s\n' "$out" | grep -v '^$' | tail -3 | tr '\n' ' ' | cut -c1-500)
    if [ "$why" != "$(cat $D/$N.refused 2>/dev/null)" ]; then
      printf '%s' "$why" > $D/$N.refused
      ttp note "task #1574 $A: submit of the $LABEL job refused or waiting $(now) (rc $rc): $why; the chain retries every 60 s" >> $D/$N.log 2>&1 || true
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
  printf 'ID=flash-t1574-%s\nTASK=t1574\nCONFIG=flash-t1574-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1574.sh %s %s 570 %s %s\n' \
    $A $LABEL $R $P/t636/env636.yaml $D $SHA $LABEL "$PLAN" "$OPT" > $spec.tmp && mv $spec.tmp $spec
  while :; do
    [ "$(ran)" -lt "$MAXJOBS" ] || { say "job cap $MAXJOBS of $A reached: $(state)"; AFAIL=16; break; }
    [ "$(ran_all)" -lt "$CAP" ] || { say "job cap $CAP of the chain reached: $(state)"; AFAIL=17; break; }
    CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0; t=0
    while [ $t -lt 30 ]; do  # one job that starts; a cancel or an expiry in the queue is no try
      t=$((t + 1)); k=$((k + 1))
      bash $D/run1574.sh $SHA $LABEL check "$PLAN" "$OPT" >> $D/$N.log 2>&1 || { say "$A.$k input check failed (nothing submitted): $(tail -1 $D/$N.log)"; AFAIL=13; return 0; }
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
      ttp note "task #1574 $A: blx04 job $CHAIN_JOB_ID ($LABEL) ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): $(state)$why" >> $D/$N.log 2>&1 || true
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
    if [ $a = ld ] && [ $AFAIL = 0 ]; then  # the task's FIRST line, model-free
      first=$(T1526_ROOT=$R $PY $D/first1574.py 2>> $D/$N.log) && ttp note "FIRST: $first" >> $D/$N.log 2>&1 || true
    fi
  done
}
arms 3<<EOF
b $BASE flashon-b1574 $TX,$KF,$U Flash 10 s text mo and first keyframe ex4 as served (bucket 76800) and 10 s first + last
ld $BASE flashld-t1574 $TX,$KF Flash 10 s text at the driver's rung 73728 and first keyframe at 75776, floor off
h1 $H1 flashon-h1574t $TX,$KF,$U the same plan at head H1: text at bucket 73728, the rest unchanged
h2 $H2 flashon-h1574k $TX,$KF,$U the same plan at head H2: text at 73728, first keyframe at 75776, first + last unchanged
b5 $BASE flashon-b1574s $U5 Flash 5 s text and 5 s first keyframe at the base, seed 44, a process of their own
h15 $H1 flashon-h11574s $U5 the same at head H1
h25 $H2 flashon-h21574s $U5 the same at head H2
s $BASE flashld-s1574 $TX,$KF Flash 10 s text at 74752 and first keyframe at 76288, floor off: the spread arm
EOF
# BYTES: model-free, the heads against the base's clips and against the driver-rung arms.
if [ $STOP = 0 ]; then
  rm -f $R/BYTES-1574.txt
  cpu $D/bytes1574.py || true
  say "bytes: $(grep '^BYTES TOTAL' $R/BYTES-1574.txt 2>/dev/null | tail -1)"
fi
T=$R/RESULT-1574.txt.tmp
{ echo "CHAIN1574 (base $BASE, H1 $H1, H2 $H2): Flash 10 s text at 73728 and first keyframe at 75776 against 76800 as served"
  echo "jobs (id, status, exit):"; cat $D/$N.results 2>/dev/null
  echo "arms (0 = the plan is kept):$SUMMARY; chain fail=$FAIL $(now)"
  if [ -e $R/BYTES-1574.txt ]; then cat $R/BYTES-1574.txt; else echo "BYTES-C: not run"; fi
  [ ! -e $D/$N.safety_stop ] || { echo "safety stop:"; cat $D/$N.safety_stop; }
  echo "CHAIN1574 DONE"; } > $T
mv $T $R/RESULT-1574.txt
ENDED=1
say "chain done fail=$FAIL:$SUMMARY"
