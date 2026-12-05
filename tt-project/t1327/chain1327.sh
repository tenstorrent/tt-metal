#!/bin/bash
# chain1327.sh <name> <label> <plan> [-] [<max jobs, default 2>] [<expected new data, G>]
# A copy of task #1316's chain1316.sh for task #1327 (the user's order o497, message id 3131: video decode tile
# overlap 32 by default where it passes). One named job of task #1327 on blx04's broker: run1327.sh <label> 570 <plan> (600 s,
# preemptable). A job that kept only part of its plan (exit 7), or that a preempt or a kill ended, is followed by one
# more that renders the rest (the driver skips kept clips), while the caps allow. A job cancelled or expired in the
# queue never started and is no try; nor is one the broker ended or lost before our script printed a line, up to 3
# times a chain. A failed test (exit 6) stops the chain: one job per fix of the driver.
# The submit writes a note starting LINE: at once; a job still in the line 20 minutes later gets one WAIT20: note.
# A refused or waiting submit writes its reason in a note at once (each new reason once); no notify from here.
# No measure runs here: the post steps run after the jobs.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1327; RO=$R; P=/home/smarton/fasth3/tt-metal/tt-project
N=${1:?name}; LABEL=${2:?label}; PLAN=${3:?plan}; OPT=${4:--}; MAXJOBS=${5:-2}; NEWG=${6:-1}
# One driver a chain: a second call for the same name finds that driver, waits for it to end and keeps its result:
# never two drivers on one state file.
PIDF=$D/$N.pid; other=$(cat $PIDF 2>/dev/null || true)
if [ -n "$other" ] && [ "$other" != $$ ] && tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1327.sh $N "; then
  echo "$N: driver $other of this chain already runs; waiting for it $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.log
  while tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1327.sh $N "; do sleep 20; done
  exit 0
fi
echo $$ > $PIDF
CAP=11  # the task's cap over every chain's .ran file: 3 jobs planned (ErosMax cells, its 15 s cell, old Eros), the
# default-path run, and one more each where the clock or the old Eros weights build cuts a job (7, all used by the
# after-switch case); then the default-path runs of the second default's head (labels df2 and ed2), one more each
# where the clock cuts a job
SHA=$(cat $D/sha.$LABEL 2>/dev/null || echo a7d5d4bbed6274cb676e48094b4731f289cbc369); RUN=run1327.sh; TREE="ltx-rt commit"
export FH_URGENT_TASK=t1327
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1
FAIL=0; nostart=0; FAULTS='fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl'
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
state() { echo "$(ls $RO/out/$LABEL/*.json 2>/dev/null | grep -c . || true) clips kept under $LABEL"; }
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
  local out rc=0 id why
  out=$($D/blx04-submit.sh "$1" 2>&1) || rc=$?
  printf '%s\n' "$out"
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  if [ -n "$id" ]; then
    rm -f $D/$N.refused
    ttp note "LINE: task #1327 $N: blx04 job $id submitted $(now) ($LABEL on $TREE ${SHA:0:12}, 600 s preemptable, expected new data $NEWG G), place $(place "$id") in line; ahead of it: $(ahead "$id")" >> $D/$N.log 2>&1 || true
    ( t0=$(date +%s); sleep 20m
      p=$(place "$id"); case "$p" in 0*) exit 0 ;; esac
      ttp note "WAIT20: task #1327 $N: blx04 job $id has waited $(( ($(date +%s) - t0) / 60 )) minutes in the line (place $p) $(now); ahead of it: $(ahead "$id")" >> $D/$N.log 2>&1 || true
    ) < /dev/null > /dev/null 2>&1 &
  else
    # refused or made to wait: the exact reason in a note at once, each new reason once
    why=$(printf '%s\n' "$out" | grep -v '^$' | tail -3 | tr '\n' ' ' | cut -c1-500)
    if [ "$why" != "$(cat $D/$N.refused 2>/dev/null)" ]; then
      printf '%s' "$why" > $D/$N.refused
      ttp note "task #1327 $N: submit of the $LABEL job refused or waiting $(now) (rc $rc): $why; the chain retries every 60 s" >> $D/$N.log 2>&1 || true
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
printf 'ID=t1327-%s\nTASK=t1327\nCONFIG=t1327-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/%s %s 570 %s %s\n' \
  $N $LABEL $RO $P/t636/env636.yaml $D $RUN $LABEL "$PLAN" "$OPT" > $spec.tmp && mv $spec.tmp $spec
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
    if [ "$CHAIN_JOB_EXIT" != 0 ] && [ -n "$CHAIN_JOB_ID" ] && [ $nostart -lt 3 ] && ! { [ -n "$L" ] && grep -aqE "(^|\\] )(LABEL=|T1327)|$FAULTS" "$L"; }; then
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
  why=; [ ! -s $RO/out/$LABEL/stopped ] || why=" ($(head -c 300 $RO/out/$LABEL/stopped | tr '\n' ' '))"
  if [ $new = 1 ]; then
    say "$N.$k job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04: $(state)$why"
    ttp note "task #1327 $N: blx04 job $CHAIN_JOB_ID ($LABEL) ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): $(state)$why" >> $D/$N.log 2>&1 || true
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
