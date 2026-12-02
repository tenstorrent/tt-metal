#!/bin/bash
# t1112 chain: blx04 broker jobs of run1112.sh <commit> <label> (600 s, preemptable), one job a label, the labels in
# the order given (blx04's submit script lets one job of a task wait or run at a time). At most 4 jobs that started
# over the whole task (3 jobs and one retry; chain1112.ran lists them). The one retry follows a job a user's job or a
# kill ended with no clip kept. A job that kept seed 42 only is the label's result: no job for seed 44 alone. A job
# cancelled or expired in the queue never started and is no try.
# After each label's job post1112.sh exports its clips (crf 17) and cuts their strips; it runs no measure.
# Launch: ttp detach chain1112 --idle-ok "waits on the blx04 broker" -- bash chain1112.sh <commit> attn mlp
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1112; P=/home/smarton/fasth3/tt-metal/tt-project
SHA=${1:?commit}; shift; [ $# -ge 1 ] || { echo "labels?"; exit 2; }
N=chain1112; CAP=${T1112_MAXJOBS:-4}
export FH_URGENT_TASK=t1112
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
[ ! -s $D/$N.results ] || echo "relaunch $(TZ=America/Los_Angeles date '+%H:%M PST'): $*" >> $D/$N.results
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=$#
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; wait; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
state() { echo "$(ls $R/out/$1/*.ok 2>/dev/null | grep -c . || true) clips kept"; }
ran_all() { sort -u $D/$N.ran 2>/dev/null | grep -c . || true; }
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
  local out rc=0 id
  out=$($D/blx04-submit.sh "$1" 2>&1) || rc=$?
  printf '%s\n' "$out"
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  [ -z "$id" ] || ttp note "task #1112 layer-kind pick: blx04 job $id ($LABEL, ltx-rt ${SHA:0:12}) submitted $(now), place $(place "$id") in line, 600 s, preemptable" >> $D/$N.log 2>&1 || true
  return $rc
}
# the label's export and strips, beside the next label's job (CPU work never waits); no measure here
post() { ( bash $D/post1112.sh $1 >> $D/post-$1.log 2>&1; echo $? > $D/post-$1.done ) & }
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; FAIL=11; exit 0; }
  sleep 120; done
for LABEL in "$@"; do
  t=$(grep -cE "^$LABEL\.[0-9]+[[:space:]]+end[[:space:]]" $CHAIN_STATE 2>/dev/null || true); t=${t:-0}
  if ls $R/out/$LABEL/*-s42.ok > /dev/null 2>&1; then  # a relaunch: the label has its result
    say "$LABEL: seed 42 is kept already ($(state $LABEL)): no job"; post $LABEL; continue
  fi
  spec=$D/spec-$LABEL.txt
  printf 'ID=t1112-%s\nTASK=t1112\nCONFIG=t1112-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1112.sh %s %s\n' \
    $LABEL $LABEL $R $P/t636/env636.yaml $D "$SHA" $LABEL > $spec.tmp && mv $spec.tmp $spec
  while :; do
    j=$(ran_all)
    [ "$j" -lt "$CAP" ] || { say "job cap $CAP reached before $LABEL: $(state $LABEL)"; FAIL=16; break 2; }
    CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0
    while [ $t -lt 30 ]; do  # one job that starts; a cancel or an expiry in the queue is no try
      t=$((t + 1))
      bash $D/run1112.sh "$SHA" $LABEL check >> $D/$N.log 2>&1 || { say "$LABEL.$t input check failed (nothing submitted): $(tail -1 $D/$N.log)"; FAIL=13; break 3; }
      rc=0; chain_job $LABEL.$t submit $spec < /dev/null || rc=$?
      L=; [ -z "$CHAIN_JOB_ID" ] || L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
      if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
        hold=$(running_id); n=0
        say "$LABEL.$t job=$CHAIN_JOB_ID cancelled in the queue (no try); waits for job ${hold:-none} to end"
        while [ -n "$hold" ] && [ "$(running_id)" = "$hold" ] && [ $n -lt 90 ]; do n=$((n + 1)); sleep 60; done
        continue
      fi
      if [ "$CHAIN_JOB_STATUS" = expired ]; then say "$LABEL.$t job=$CHAIN_JOB_ID expired in the queue with a host reboot (no try)"; continue; fi
      started=1; break
    done
    [ $started = 1 ] || { say "$LABEL: no job started in $t submits"; FAIL=12; break 2; }
    [ -n "$CHAIN_JOB_ID" ] || { say "$LABEL.$t: no job id (rc=$rc): chain stops"; FAIL=12; break 2; }
    new=1; grep -qx "$CHAIN_JOB_ID" $D/$N.ran 2>/dev/null && new=0
    echo "$CHAIN_JOB_ID" >> $D/$N.ran; echo "$LABEL $CHAIN_JOB_ID" >> $D/$N.jobs
    if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
      say "device fault after our job $CHAIN_JOB_ID: stopped, no retry"
      ttp progress report failure --key t1112-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
      FAIL=99; break 2
    fi
    if [ $new = 1 ]; then
      say "$LABEL.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04: $(state $LABEL)"
      ttp note "task #1112 layer-kind pick: blx04 job $CHAIN_JOB_ID ($LABEL; job $(ran_all), $CAP at most) ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): $(state $LABEL)" >> $D/$N.log 2>&1 || true
      k=failure; { [ "$CHAIN_JOB_EXIT" = 0 ] || [ "$CHAIN_JOB_EXIT" = 7 ]; } && k=result
      ttp progress report $k --key t1112-$LABEL-$t "blx04 job $CHAIN_JOB_ID: exit=$CHAIN_JOB_EXIT status=$CHAIN_JOB_STATUS $(state $LABEL)" >> $D/$N.log 2>&1 || true
    fi
    [ "$CHAIN_JOB_EXIT" != 0 ] || break
    if ls $R/out/$LABEL/*-s42.ok > /dev/null 2>&1; then
      say "$LABEL: job $CHAIN_JOB_ID kept seed 42 only (exit $CHAIN_JOB_EXIT, $CHAIN_JOB_STATUS): the label's result, no job for seed 44 alone"; break
    fi
    # no clip kept. Not the change's failure when a user's job took the box, or a kill: the task's one retry
    if { [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; } && [ ! -e $D/$N.retry ]; then
      echo "$LABEL $CHAIN_JOB_ID" > $D/$N.retry
      say "job $CHAIN_JOB_ID ended by a preempt or a kill (status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT) with no clip: the one retry"
      sleep 120  # users go first: the next job waits its turn
      continue
    fi
    FAIL=1; say "job $CHAIN_JOB_ID ended ${CHAIN_JOB_EXIT:-unsubmitted} ($CHAIN_JOB_STATUS) with no clip: chain stops, no retry"; break 2
  done
  post $LABEL
done
wait
say "chain done fail=$FAIL jobs=$(ran_all): $(for l in "$@"; do echo -n "$l $(state $l); "; done)"
