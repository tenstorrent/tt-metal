#!/bin/bash
# chain1318.sh <name> <label> <plan or @plan file> [<optional plan>|-] [<max jobs, default 3>]
# A copy of task #1302's chain1302.sh for task #1318 (two passes for portrait and square on three seeds, order o497,
# message id 3131). One named chain of task #1318 on blx04's broker: run1318.sh <label> 570 <plan> <optional plan>
# (600 s, preemptable, one model load, a whole shape group a job). A job that kept only part of its plan (exit 7), or
# that a preempt or a kill ended, is followed by one more that renders the rest (the driver skips kept clips), while
# the task's cap of 4 jobs allows. A job cancelled or expired in the queue never started and is no try; nor is one the
# broker ended or lost before our script printed a line, up to 3 times a chain.
# A refused or waiting submit writes its reason in a note at once (each new reason once); a job that is not running
# 20 minutes after its first submit try gets one note starting WAIT20: with the minutes and what is ahead of it.
# No notify from here. No measure runs here: the rows are made after the jobs.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1318; P=/home/smarton/fasth3/tt-metal/tt-project
N=${1:?name}; LABEL=${2:?label}; PLAN=${3:?plan}; OPT=${4:--}; MAXJOBS=${5:-3}
# One driver a chain: a second call for the same name finds that driver, waits for it to end and keeps its result:
# never two drivers on one state file.
PIDF=$D/$N.pid; other=$(cat $PIDF 2>/dev/null || true)
if [ -n "$other" ] && [ "$other" != $$ ] && tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1318.sh $N "; then
  echo "$N: driver $other of this chain already runs; waiting for it $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.log
  while tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1318.sh $N "; do sleep 20; done
  exit 0
fi
echo $$ > $PIDF
# The task's cap is 4 jobs (2 planned, 2 for what the clock cuts), counted over every chain's .ran file.
CAP=4
SHA=$(cat $R/tree-f08d45a1ebf1/COMMIT); RUN=run1318.sh; TREE="our ltx-rt landing"
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; mv -f "$M" "$M.old" 2>/dev/null || true
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1
FAIL=0; nostart=0; FAULTS='fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl'
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; unwatch; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
at() { TZ=America/Los_Angeles date -d "@$1" '+%H:%M PST'; }
queued() { tt-device-mcp status 2>/dev/null | awk -v id="$1" '/^QUEUED/ { q = 1; next } /^RECENT/ { q = 0 } q && $2 == id { f = 1 } END { exit !f }'; }
# the watcher of the job in line: stopped by its own pid, and only while it is this chain's
unwatch() { local w; w=$(cat $D/$N.watch 2>/dev/null || true); : > $D/$N.watch
  [ -z "$w" ] || [ "$w" = $$ ] || ! tr '\0' ' ' < /proc/$w/cmdline 2>/dev/null | grep -q "chain1318.sh $N " || kill "$w" 2>/dev/null || true; }
say() { echo "$* $(now)" >> $D/$N.results; }
state() { echo "$(ls $R/out/$LABEL/*.json 2>/dev/null | grep -c . || true) clips kept under $LABEL"; }
ran() { sort -u $D/$N.ran 2>/dev/null | grep -c . || true; }
ran_all() { cat $D/*.ran 2>/dev/null | sort -u | grep -c . || true; }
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
  local out rc=0 id why s w
  [ -s $D/$N.since ] || date +%s > $D/$N.since  # the first submit try of this job: its wait is counted from here
  s=$(cat $D/$N.since)
  out=$($D/blx04-submit.sh "$1" 2>&1) || rc=$?
  printf '%s\n' "$out"
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  if [ -n "$id" ]; then
    : > $D/$N.refused
    ttp note "LINE: task #1318 $N: blx04 job $id ($LABEL on $TREE ${SHA:0:12}; plan ${PLAN##*/}; optional $OPT) submitted $(now), place $(place "$id") in line, 600 s preemptable; ahead of it: $(ahead "$id")" >> $D/$N.log 2>&1 || true
    # one WAIT20 note if the job is still in line 20 minutes after its first submit try
    ( while queued "$id"; do
        w=$(( ($(date +%s) - s) / 60 ))
        if [ $w -ge 20 ]; then
          [ -e $D/$N.wait20 ] || { : > $D/$N.wait20; ttp note "WAIT20: task #1318 $N: blx04 job $id ($LABEL, plan ${PLAN##*/}) is $w min in the broker's line (first submit try $(at $s)); ahead of it: $(ahead "$id")" || true; }
          break
        fi
        sleep 30
      done ) < /dev/null >> $D/$N.log 2>&1 &
    echo $! > $D/$N.watch
  else
    # refused or made to wait: the exact reason in a note at once, each new reason once
    why=$(printf '%s\n' "$out" | grep -v '^$' | tail -3 | tr '\n' ' ' | cut -c1-500)
    if [ "$why" != "$(cat $D/$N.refused 2>/dev/null)" ]; then
      printf '%s' "$why" > $D/$N.refused
      ttp note "task #1318 $N: submit of the $LABEL job refused or waiting $(now) (rc $rc): $why; the chain retries every 60 s" >> $D/$N.log 2>&1 || true
    fi
    w=$(( ($(date +%s) - s) / 60 ))
    if [ $w -ge 20 ] && [ ! -e $D/$N.wait20 ]; then
      : > $D/$N.wait20
      ttp note "WAIT20: task #1318 $N: $w min and the $LABEL job (plan ${PLAN##*/}) is not in the broker's line yet (first submit try $(at $s)): $why; in the broker now: $(ahead 0)" >> $D/$N.log 2>&1 || true
    fi
  fi
  return $rc
}
ahead() { tt-device-mcp status 2>/dev/null | awk -v id="$1" '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0; q = 1; next } /^RECENT/ { q = 0 } r && $1 ~ /^[0-9]+$/ { s = s " running " $1 " (" cmd($0) ")" } q && $2 ~ /^[0-9]+$/ { if ($2 == id) q = 0; else s = s " queued " $2 " (" cmd($0) ")" } END { print (s == "" ? " nothing" : s) } function cmd(l,   m) { if (match(l, /(quad|sulphur|t[0-9][0-9][0-9]+)/)) return substr(l, RSTART, RLENGTH); return "another job" }'; }
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; FAIL=11; exit 0; }
  sleep 120; done
k=$(cut -f1 $CHAIN_STATE 2>/dev/null | grep -E "^$N\.[0-9]+$" | sort -u | grep -c . || true); k=${k:-0}
# a key a stop left without its end is taken up again by chain_job, not submitted twice
case "$(tail -1 $CHAIN_STATE 2>/dev/null | cut -f2)" in job | pending) k=$((k - 1)) ;; esac
spec=$D/spec-$N.txt
printf 'ID=t1318-%s\nTASK=t1318\nCONFIG=t1318-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/%s %s 570 %s %s\n' \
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
    if [ "$CHAIN_JOB_EXIT" != 0 ] && [ -n "$CHAIN_JOB_ID" ] && [ $nostart -lt 3 ] && ! { [ -n "$L" ] && grep -aqE "(^|\\] )(LABEL=|T1318)|$FAULTS" "$L"; }; then
      nostart=$((nostart + 1))
      say "$N.$k job=$CHAIN_JOB_ID ended ${CHAIN_JOB_STATUS:-unknown} before our script ran (dropped from the line; no try, $nostart of 3)"
      sleep 120; continue
    fi
    started=1; break
  done
  unwatch; rm -f $D/$N.since $D/$N.wait20  # the next job's wait is counted anew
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
    ttp note "task #1318 $N: blx04 job $CHAIN_JOB_ID ($LABEL) ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): $(state)$why" >> $D/$N.log 2>&1 || true
  fi
  ttp progress report result --key "$N.$k" "blx04 job $CHAIN_JOB_ID ($LABEL) exit $CHAIN_JOB_EXIT: $(state)" >> $D/$N.log 2>&1 || true
  [ "$CHAIN_JOB_EXIT" != 0 ] || break
  if [ "$CHAIN_JOB_EXIT" = 7 ]; then say "job $CHAIN_JOB_ID kept part of its plan: one more job renders the rest if a job is left"; continue; fi
  if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; then
    say "job $CHAIN_JOB_ID ended by a preempt or a kill (status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT): retried once if a job is left"
    sleep 120  # users go first: the next job waits its turn
    continue
  fi
  FAIL=1; say "job $CHAIN_JOB_ID ended ${CHAIN_JOB_EXIT:-unsubmitted}: chain stops, no retry"; break
done
say "chain done fail=$FAIL jobs=$(ran): $(state)"
