#!/bin/bash
# chain1603.sh <commit>
# Task 1603's copy of t1584/chain1584.sh: Flash's own rung 109568 (text requests) on the four shapes that one seed
# (44, task 1584) left open, seeds 42 and 43: per shape one warm-up clip and the two mo row clips, rung on (served
# keys) and off (MINIMAX_H3_AGMM_TABLE_FLOOR=0 at load), on the shared build (run1603.sh), one model load a job:
#    on15  flashon-t1603-15   15 s 768x1344, 15 s 1536x672     off15 flashoff-t1603-15  the same
#    on14  flashon-t1603-14   14 s 1344x768, 14 s 768x1344     off14 flashoff-t1603-14  the same
# 4 jobs planned, 6 at most (a preempted job with no new clip does not count, twice at most); an arm may take 2 jobs.
# blx04 is used only while no lane box is READY (bin/fasth3-lanes.txt): before each on/off pair the chain reads the
# lanes' READY files and, when one is there, submits nothing more here (the pair is marked lane-ready in the result;
# on and off of a shape stay on one box). Same loop (chain_job, state file t1603/chain1603.state, 600 s preemptable
# jobs, one in the line at a time). It writes /home/smarton/fasth3/data/t1526/RESULT-1603.txt, last line `CHAIN1603 DONE`.
#   ttp detach chain1603 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1603/chain1603.sh 632e733c6260
set -o pipefail
# blx04 is the last resort (bin/fasth3-blx04-last-resort): why these jobs run here and not on a lane box.
export FASTH3_BLX04_REASON="${FASTH3_BLX04_REASON:-task 1603 spec: only while no lane box is READY; the check decides what is named for serving tonight (read before each on/off pair: no READY file on yyz2-d30u08, yyz2-c21u08, yyz2-d26u08)}"
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1526; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain1603; MAXJOBS=2; CAP=${CHAIN1603_CAP:-6}; OPT=-; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
HEAD=$(cat $R/tree-$(echo "${1:?head commit}" | cut -c1-12)/COMMIT 2>/dev/null)
[ -n "$HEAD" ] || { echo "chain1603: no tree copy of $1 under $R (git archive of the head, with its COMMIT file)"; exit 3; }
[ -e $R/jit ] && [ -e $R/jit.copied ] || { echo "chain1603: no kernel cache $R/jit (with $R/jit.copied)"; exit 3; }
Z1=z768x1344; Z2=z1536x672
plan() { local z o=; for z in "$@"; do z=${z:+$z-}; o="$o,wmos-${z}$F-f6-t-s42,mos-${z}$F-f6-t-s42,mos-${z}$F-f6-t-s43"; done; echo "${o#,}"; }
F=n362; P15=$(plan $Z1 $Z2)
F=n345; P14=$(plan "" $Z1)
# One driver: a second call finds the first, waits for it to end and keeps its result: never two on one state file.
PIDF=$D/$N.pid; other=$(cat $PIDF 2>/dev/null || true)
if [ -n "$other" ] && [ "$other" != $$ ] && tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1603.sh "; then
  echo "$N: driver $other already runs; waiting for it $(TZ=America/Toronto date '+%H:%M EST')" >> $D/$N.log
  while tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1603.sh "; do sleep 20; done
  exit 0
fi
echo $$ > $PIDF
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; mv -f "$M" "$M.old" 2>/dev/null || true
# One submit a chain_job call (CHAIN_SUBMIT_TRIES=1): arm() below decides what a refused submit means.
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=4
FAIL=0; STOP=0; nostart=0; GAIN="rows by a later read of task 1603"; FAULTS='fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl'
# A driver ended from outside (a reboot, a kill) before its last line leaves 75, never a clean 0.
ENDED=0; trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; [ $rc != 0 ] || [ $ENDED = 1 ] || rc=75; printf "%s\n%s\n" "$rc" "$GAIN" > "$M"' EXIT
now() { TZ=America/Toronto date '+%H:%M EST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
state() { echo "$(ls $R/out/$LABEL/*.json 2>/dev/null | grep -c . || true) clips kept under $LABEL"; }
# a job preempted or killed with no new clip is listed in $N.free and does not count (twice at most)
free() { sort -u $D/$N.free 2>/dev/null; echo none; }
ran() { sort -u $D/$N.$A.ran 2>/dev/null | grep -vxFf <(free) | grep -c . || true; }
ran_all() { cat $D/$N.*.ran 2>/dev/null | sort -u | grep -vxFf <(free) | grep -c . || true; }
mp4s() { ls $R/out/$LABEL/*.mp4 2>/dev/null | grep -v -- "/$LABEL-w" | grep -c . || true; }  # row clips, warm-ups left out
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
    ttp note "LINE: task #1603 $A: blx04 job $id ($LABEL on $TREE ${SHA:0:12}; plan $PLAN; optional $OPT) submitted $(now), place $(place "$id") in line, 600 s preemptable; ahead of it: $(ahead "$id")" >> $D/$N.log 2>&1 || true
  else
    # refused or made to wait: the exact reason in a note at once, each new reason once
    why=$(printf '%s\n' "$out" | grep -v '^$' | tail -3 | tr '\n' ' ' | cut -c1-500)
    if [ "$why" != "$(cat $D/$N.refused 2>/dev/null)" ]; then
      printf '%s' "$why" > $D/$N.refused
      ttp note "task #1603 $A: submit of the $LABEL job refused or waiting $(now) (rc $rc): $why; the chain retries every 60 s" >> $D/$N.log 2>&1 || true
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
  printf 'ID=flash-t1603-%s\nTASK=t1603\nCONFIG=flash-t1603-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1603.sh %s %s 570 %s %s\n' \
    $A $LABEL $R $P/t636/env636.yaml $D $SHA $LABEL "$PLAN" "$OPT" > $spec.tmp && mv $spec.tmp $spec
  while :; do
    [ "$(ran)" -lt "$MAXJOBS" ] || { say "job cap $MAXJOBS of $A reached: $(state)"; AFAIL=16; break; }
    [ "$(ran_all)" -lt "$CAP" ] || { say "job cap $CAP of the chain reached: $(state)"; AFAIL=17; break; }
    CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0; t=0; n0=$(mp4s)
    while [ $t -lt 30 ]; do  # one job that starts; a cancel or an expiry in the queue is no try
      t=$((t + 1)); k=$((k + 1))
      bash $D/run1603.sh $SHA $LABEL check "$PLAN" "$OPT" >> $D/$N.log 2>&1 || { say "$A.$k input check failed (nothing submitted): $(tail -1 $D/$N.log)"; AFAIL=13; return 0; }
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
      ttp note "task #1603 $A: blx04 job $CHAIN_JOB_ID ($LABEL) ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): $(state)$why" >> $D/$N.log 2>&1 || true
    fi
    ttp progress report result --key "$A.$k" "blx04 job $CHAIN_JOB_ID ($LABEL) exit $CHAIN_JOB_EXIT: $(state)" >> $D/$N.log 2>&1 || true
    [ "$CHAIN_JOB_EXIT" != 0 ] || break
    if { [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; } && [ $new = 1 ] && [ "$(mp4s)" = "$n0" ] && [ "$(free | grep -c .)" -lt 3 ]; then
      echo "$CHAIN_JOB_ID" >> $D/$N.free; say "job $CHAIN_JOB_ID was stopped with no new row clip: it does not count"
    fi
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

# lane_ready: 0 and the alias when a lane of bin/fasth3-lanes.txt has its READY file (read only, 15 s an alias)
lane_ready() {
  local al lock dir
  while read -r al lock dir _; do
    case $al in ''|\#*) continue ;; esac
    case $dir in /*) ;; *) continue ;; esac
    if timeout 15 ssh -n -o BatchMode=yes -o ConnectTimeout=8 "$al" "test -e $dir/READY" 2>/dev/null; then echo "$al"; return 0; fi
  done < $P/harness/bin/fasth3-lanes.txt
  return 1
}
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
MAXJOBS=2; A=none
if LANE=$(lane_ready); then
  STOP=2; echo "$LANE" > $D/$N.lane; SUMMARY="$SUMMARY on15=lane-ready off15=lane-ready"; say "15 s pair not submitted on blx04: lane $LANE is READY"
else
arms 3<<EOF
on15 $HEAD flashon-t1603-15 $P15 Flash 15 s text mo at 768x1344 and 1536x672, seeds 42 and 43, served keys (rung 109568)
off15 $HEAD flashoff-t1603-15 $P15 the same with MINIMAX_H3_AGMM_TABLE_FLOOR=0 (111616)
EOF
fi
A=none
if [ $STOP != 0 ] || [ $((CAP - $(ran_all))) -lt 2 ]; then
  SUMMARY="$SUMMARY on14=not-run off14=not-run"; say "14 s arms not run: $(ran_all) of $CAP jobs used, stop=$STOP"
elif LANE=$(lane_ready); then
  STOP=2; echo "$LANE" > $D/$N.lane; SUMMARY="$SUMMARY on14=lane-ready off14=lane-ready"; say "14 s pair not submitted on blx04: lane $LANE is READY"
else
arms 3<<EOF
on14 $HEAD flashon-t1603-14 $P14 Flash 14 s text mo at 1344x768 and 768x1344, seeds 42 and 43, served keys (rung 109568)
off14 $HEAD flashoff-t1603-14 $P14 the same with MINIMAX_H3_AGMM_TABLE_FLOOR=0 (111616)
EOF
fi
T=$R/RESULT-1603.txt.tmp
{ echo "CHAIN1603 ($HEAD): four Flash text shapes, rung 109568 on and off, mo seeds 42 and 43"
  echo "jobs (id, status, exit):"; cat $D/$N.results 2>/dev/null
  echo "arms (0 = the plan is kept):$SUMMARY; chain fail=$FAIL $(now)"
  echo "jobs counted: $(ran_all) of $CAP; not counted (no new clip): $(free | grep -vx none | paste -sd' ' -)"
  [ ! -e $D/$N.safety_stop ] || { echo "safety stop:"; cat $D/$N.safety_stop; }
  echo "CHAIN1603 DONE"; } > $T
mv $T $R/RESULT-1603.txt
ENDED=1
say "chain done fail=$FAIL:$SUMMARY"
