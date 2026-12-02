#!/bin/bash
# t1115 chain: blx04 broker jobs of run1115.sh <label> (600 s, preemptable), one after another, until the label's plan
# (<label>.plan, read with COMMIT.run at each job's start) is all kept or <max jobs> of this launch have started
# (default 2). A job that kept new clips and ran out of time (exit 7) is followed by the next; a job a user's job or a
# kill ended is tried again (the task's 2 retries: chain1115.retries). At most 10 jobs that started over the whole
# task (8 and 2 retries; chain1115.ran lists them). A job cancelled or expired in the queue never started: no try.
# After each job post1115.py exports its clips (crf 17), builds their strips and the chain sends the strips' note.
# Launch: ttp detach chain1115 --idle-ok "waits on the blx04 broker" -- bash chain1115.sh m [<max jobs>]
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1115; P=/home/smarton/fasth3/tt-metal/tt-project
LABEL=${1:?label}; MAX=${2:-2}
N=chain1115; CAP=10
export FH_URGENT_TASK=t1115
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
echo "launch $(TZ=America/Los_Angeles date '+%H:%M PST'): $*" >> $D/$N.results
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=$MAX
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
kept() { ls $R/out/$LABEL/*.json 2>/dev/null | grep -c . || true; }
state() { echo "$(kept) clips kept$([ -s $R/out/$LABEL/stopped ] && echo "; $(head -c 300 $R/out/$LABEL/stopped | head -1)")"; }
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
  [ -z "$id" ] || ttp note "task #1115 start and last picture with references: blx04 job $id ($LABEL, tree $(head -c 12 $D/COMMIT.run)) submitted $(now), place $(place "$id") in line, 600 s, preemptable" >> $D/$N.log 2>&1 || true
  return $rc
}
post() {  # the job's export and strips (CPU), then the strips' note to the user
  local note=$D/strips-$LABEL-$1.txt rc=0
  $P/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I $D/post1115.py $LABEL $note >> $D/post-$LABEL.log 2>&1 || rc=$?
  [ $rc = 0 ] || say "post of $LABEL after job $1: exit $rc ($(grep -a FAILED $D/post-$LABEL.log | tail -1))"
  [ ! -s $note ] || [ -e $note.sent ] || { ttp notify --severity normal "$(cat $note)" >> $D/$N.log 2>&1 && touch $note.sent; } || true
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; FAIL=11; exit 0; }
  sleep 120; done
spec=$D/spec-$LABEL.txt
printf 'ID=t1115-%s\nTASK=t1115\nCONFIG=t1115-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1115.sh %s\n' \
  $LABEL $LABEL $R $P/t636/env636.yaml $D $LABEL > $spec.tmp && mv $spec.tmp $spec
t=$(grep -cE "^$LABEL\.[0-9]+[[:space:]]+end[[:space:]]" $CHAIN_STATE 2>/dev/null || true); t=${t:-0}
launched=0
while :; do
  [ $launched -lt "$MAX" ] || { say "$MAX job(s) of this launch started: $(state)"; break; }
  [ "$(ran_all)" -lt "$CAP" ] || { say "job cap $CAP reached: $(state)"; FAIL=16; break; }
  CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0; before=$(kept); tries=0
  while [ $tries -lt 30 ]; do  # one job that starts; a cancel or an expiry in the queue is no try
    tries=$((tries + 1)); t=$((t + 1))
    bash $D/run1115.sh $LABEL check >> $D/$N.log 2>&1 || { say "$LABEL.$t input check failed (nothing submitted): $(tail -1 $D/$N.log)"; FAIL=13; break 2; }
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
  [ $started = 1 ] || { say "$LABEL: no job started in $tries submits"; FAIL=12; break; }
  [ -n "$CHAIN_JOB_ID" ] || { say "$LABEL.$t: no job id (rc=$rc): chain stops"; FAIL=12; break; }
  launched=$((launched + 1))
  new=1; grep -qx "$CHAIN_JOB_ID" $D/$N.ran 2>/dev/null && new=0
  echo "$CHAIN_JOB_ID" >> $D/$N.ran; echo "$LABEL $CHAIN_JOB_ID $(head -c 12 $D/COMMIT.run)" >> $D/$N.jobs
  if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 5 || echo 60)); then
    printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
    say "device fault after our job $CHAIN_JOB_ID: stopped, no retry"
    ttp progress report failure --key t1115-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
    FAIL=99; break
  fi
  if [ $new = 1 ]; then
    say "$LABEL.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04: $(state)"
    ttp note "task #1115 start and last picture with references: blx04 job $CHAIN_JOB_ID ($LABEL; job $(ran_all) of the task, $CAP at most) ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): $(state)" >> $D/$N.log 2>&1 || true
  fi
  post "$CHAIN_JOB_ID"
  [ "$CHAIN_JOB_EXIT" != 0 ] || break
  after=$(kept)
  if [ "$CHAIN_JOB_EXIT" = 7 ] && [ "$after" -gt "$before" ]; then
    # out of time or stopped by a user's job with clips kept: the next job goes on from them, unless nothing is left it can render
    ! grep -qE 'has no anchor argument|no picture ' $R/out/$LABEL/stopped 2>/dev/null || { say "$LABEL: the rest waits for the tree or its pictures: $(state)"; FAIL=7; break; }
    continue
  fi
  if { [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; } && [ "$(grep -c . $D/$N.retries 2>/dev/null || true)" -lt 2 ]; then
    echo "$LABEL $CHAIN_JOB_ID" >> $D/$N.retries
    say "job $CHAIN_JOB_ID ended by a preempt or a kill (status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT) with no new clip: a retry"
    launched=$((launched - 1)); sleep 120  # users go first: the next job waits its turn
    continue
  fi
  FAIL=1; say "job $CHAIN_JOB_ID ended ${CHAIN_JOB_EXIT:-unsubmitted} ($CHAIN_JOB_STATUS) with no new clip: chain stops"; break
done
say "chain done fail=$FAIL jobs=$(ran_all): $LABEL $(state)"
