#!/bin/bash
# chain1480.sh <name> <label> <plan> [<optional plan>|-] [<max jobs, default 1>]
# Task #1480's chain (head dip of the served two-pass recipe under small changes of the start noise: the ten cells of
# /home/smarton/fasth3/private/head-dip/RULE.txt, Addendum 14; order of message id 3131), a copy of task #1462's. Jobs of one
# label on blx04's broker: run1480.sh <label> 570 <plan> <optional plan> (600 s, preemptable); a job that ends with
# part of its required plan (exit 7) is followed by one more, up to <max jobs>. The task's cap is T1480_CAP jobs that
# ran (default 1: the spec allows one job), over all its chains. A job cancelled or expired in the queue never started and is no try; nor is
# one the broker ended or lost before our script printed a line, up to 3 times a chain.
# A refused or waiting submit writes its reason in a note at once (each new reason once); no notify from here.
# A job that waits more than 20 minutes in the broker's line gets one WAIT20: note (a watcher beside chain_job).
# After each job that ran, post1480.sh (when it is ready) runs beside the chain through harness/bin/fasth3-cpu.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1480; P=/home/smarton/fasth3/tt-metal/tt-project
N=${1:?name}; LABEL=${2:?label}; PLAN=${3:?plan}; OPT=${4:--}; MAXJOBS=${5:-1}
# One driver a chain: a second call for the same name finds that driver, waits for it to end and keeps its result:
# never two drivers on one state file.
PIDF=$D/$N.pid; other=$(cat $PIDF 2>/dev/null || true)
if [ -n "$other" ] && [ "$other" != $$ ] && tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1480.sh $N "; then
  echo "$N: driver $other of this chain already runs; waiting for it $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.log
  while tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1480.sh $N "; do sleep 20; done
  exit 0
fi
echo $$ > $PIDF
POSTS=
# The task's cap on jobs that ran, counted over every chain's .ran file.
CAP=${T1480_CAP:-1}
NEWG=${T1480_NEWG:-not stated}
SHA=$(cat $R/tree-1159a1ab1349/COMMIT); RUN=run1480.sh; TREE="the task branch's commit"
LINK="[task #1480](https://github.com/tenstorrent/tt-metal/tree/fasth3-opt/tt-project/t1480)"
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; mv -f "$M" "$M.old" 2>/dev/null || true
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1
FAIL=0; nostart=0; FAULTS='fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl'
# A killed driver (host shutdown, a stop by its process group) writes no end marker: the reboot of 21:36 PST 12-07
# left ja.done at 0 with no job submitted (the same fault as task 1473's chain, its commit c148015db051).
KILLED=0; trap 'KILLED=1; exit 143' TERM HUP INT
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; [ $KILLED = 1 ] || echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
state() { echo "$(ls $R/out/$LABEL/*.json 2>/dev/null | grep -c . || true) clips kept under $LABEL"; }
ran() { sort -u $D/$N.ran 2>/dev/null | grep -c . || true; }
ran_all() { cat $D/*.ran 2>/dev/null | sort -u | grep -c . || true; }
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  # Only lines after the job started count: a hold before the start is another job's fault (job 740, 12-05:
  # chip 13 left the bus in the broker's own fabric check while 740 waited; the chain stopped on that line).
  if [ -n "$L" ] && awk '/^\[Started at/ { s = 1; next } s' "$L" | grep -aqE "$FAULTS"; then
    awk '/^\[Started at/ { s = 1; next } s' "$L" | grep -aE "$FAULTS" | head -3; return 0; fi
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
    wait20 "$id" < /dev/null > /dev/null 2>&1 &
    ttp note "LINE: $LINK $N: blx04 job $id ($LABEL on $TREE ${SHA:0:12}; plan $PLAN; optional $OPT) submitted $(now), place $(place "$id") in line, 600 s preemptable; expected new data: $NEWG; ahead of it: $(ahead "$id")" >> $D/$N.log 2>&1 || true
  else
    # refused or made to wait: the exact reason in a note at once, each new reason once
    why=$(printf '%s\n' "$out" | grep -v '^$' | tail -3 | tr '\n' ' ' | cut -c1-500)
    if [ "$why" != "$(cat $D/$N.refused 2>/dev/null)" ]; then
      printf '%s' "$why" > $D/$N.refused
      ttp note "$LINK $N: submit of the $LABEL job refused or waiting $(now) (rc $rc): $why; the chain retries every 60 s" >> $D/$N.log 2>&1 || true
    fi
  fi
  return $rc
}
wait20() {  # one WAIT20: note when the job is still in the line 20 minutes after its submit
  local id=$1 t0=$(date +%s) n=0 p
  while [ $n -lt 21 ]; do n=$((n + 1)); sleep 60; p=$(place "$id"); case "$p" in 0*) return 0 ;; esac; done
  [ -e $D/$N.wait20.$id ] && return 0; : > $D/$N.wait20.$id
  ttp note "WAIT20: $LINK $N: blx04 job $id has waited $(( ($(date +%s) - t0) / 60 )) minutes in the broker's line ($(now)), place $p; ahead of it: $(ahead "$id")" >> $D/$N.log 2>&1 || true
}
ahead() { tt-device-mcp status 2>/dev/null | awk -v id="$1" '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0; q = 1; next } /^RECENT/ { q = 0 } r && $1 ~ /^[0-9]+$/ { s = s " running " $1 " (" cmd($0) ")" } q && $2 ~ /^[0-9]+$/ { if ($2 == id) q = 0; else s = s " queued " $2 " (" cmd($0) ")" } END { print (s == "" ? " nothing" : s) } function cmd(l,   m) { if (match(l, /(quad|sulphur|t[0-9][0-9][0-9]+)/)) return substr(l, RSTART, RLENGTH); return "another job" }'; }
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; FAIL=11; exit 0; }
  sleep 120; done
k=$(cut -f1 $CHAIN_STATE 2>/dev/null | grep -E "^$N\.[0-9]+$" | sort -u | grep -c . || true); k=${k:-0}
# a key a stop left without its end is taken up again by chain_job, not submitted twice
case "$(tail -1 $CHAIN_STATE 2>/dev/null | cut -f2)" in job | pending) k=$((k - 1)) ;; esac
spec=$D/spec-$N.txt
printf 'ID=t1480-%s\nTASK=t1480\nCONFIG=t1480-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/%s %s 570 %s %s\n' \
  $N $LABEL $R $P/t636/env636.yaml $D $RUN $LABEL "$PLAN" "$OPT" > $spec.tmp && mv $spec.tmp $spec
while :; do
  [ "$(ran)" -lt "$MAXJOBS" ] || { say "job cap $MAXJOBS of $N reached: $(state)"; FAIL=16; break; }
  [ "$(ran_all)" -lt "$CAP" ] || { say "job cap $CAP of the task reached: $(state)"; FAIL=17; break; }
  CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0; t=0
  while [ $t -lt 30 ]; do  # one job that starts; a cancel or an expiry in the queue is no try
    t=$((t + 1)); k=$((k + 1))
    bash $D/$RUN $LABEL check "$PLAN" "$OPT" >> $D/$N.log 2>&1 || { say "$N.$k input check failed (nothing submitted): $(tail -1 $D/$N.log)"; FAIL=13; exit 0; }
    rc=0; chain_job $N.$k submit $spec < /dev/null || rc=$?
    L=; [ -z "$CHAIN_JOB_ID" ] || L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
    if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
      hold=$(running_id); n=0
      say "$N.$k job=$CHAIN_JOB_ID cancelled in the queue (no try); waits for job ${hold:-none} to end"
      while [ -n "$hold" ] && [ "$(running_id)" = "$hold" ] && [ $n -lt 90 ]; do n=$((n + 1)); sleep 60; done
      continue
    fi
    if [ "$CHAIN_JOB_STATUS" = expired ]; then say "$N.$k job=$CHAIN_JOB_ID expired in the queue with a host reboot (no try)"; continue; fi
    # ended with no line of our run script in its log and no device fault: it never started (dropped from the line).
    # The broker log prefixes each line of ours with "[HH:MM:SS] [stdout] ".
    if [ "$CHAIN_JOB_EXIT" != 0 ] && [ -n "$CHAIN_JOB_ID" ] && [ $nostart -lt 3 ] && ! { [ -n "$L" ] && grep -aqE "(^|\\] )(LABEL=|T1480)|$FAULTS" "$L"; }; then
      nostart=$((nostart + 1))
      say "$N.$k job=$CHAIN_JOB_ID ended ${CHAIN_JOB_STATUS:-unknown} before our script ran (dropped from the line; no try, $nostart of 3)"
      sleep 120; continue
    fi
    started=1; break
  done
  [ $started = 1 ] || { say "$N: no job started in $t submits"; FAIL=12; break; }
  [ -n "$CHAIN_JOB_ID" ] || { say "$N.$k: no job id (rc=$rc): chain stops"; FAIL=12; break; }
  new=1; grep -qx "$CHAIN_JOB_ID" $D/$N.ran 2>/dev/null && new=0
  echo "$CHAIN_JOB_ID" >> $D/$N.ran
  if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 5 || echo 60)); then
    printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
    say "device fault after our job $CHAIN_JOB_ID: stopped, no retry"
    FAIL=99; exit 0
  fi
  why=; [ ! -s $R/out/$LABEL/stopped ] || why=" ($(head -c 300 $R/out/$LABEL/stopped | tr '\n' ' '))"
  if [ $new = 1 ]; then
    say "$N.$k job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04: $(state)$why"
    ttp note "$LINK $N: blx04 job $CHAIN_JOB_ID ($LABEL) ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): $(state)$why" >> $D/$N.log 2>&1 || true
  fi
  ttp progress report result --key "$N.$k" "blx04 job $CHAIN_JOB_ID ($LABEL) exit $CHAIN_JOB_EXIT: $(state)" >> $D/$N.log 2>&1 || true
  if grep -q '^# READY1480' $D/post1480.sh 2>/dev/null; then
    ( flock $D/post.lock $P/harness/bin/fasth3-cpu bash $D/post1480.sh $LABEL >> $D/$N.post.log 2>&1; echo "post after job $CHAIN_JOB_ID: rc $?" >> $D/$N.post.log ) < /dev/null > /dev/null 2>&1 &
    POSTS="$POSTS $!"
  fi
  [ "$CHAIN_JOB_EXIT" != 0 ] || break
  if [ "$CHAIN_JOB_EXIT" = 7 ]; then say "job $CHAIN_JOB_ID kept part of its plan: one more job renders the rest if a job is left"; continue; fi
  if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; then
    say "job $CHAIN_JOB_ID ended by a preempt or a kill (status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT): retried once if a job is left"
    sleep 120  # users go first: the next job waits its turn
    continue
  fi
  FAIL=1; say "job $CHAIN_JOB_ID ended ${CHAIN_JOB_EXIT:-unsubmitted}: chain stops, no retry"; break
done
for p in $POSTS; do wait "$p" 2>/dev/null || true; done
[ -z "$POSTS" ] || say "post steps: $(grep -c "^post after job" $D/$N.post.log 2>/dev/null) ended; last line: $(tail -1 $D/$N.post.log 2>/dev/null | cut -c1-200)"
say "chain done fail=$FAIL jobs=$(ran): $(state)"
