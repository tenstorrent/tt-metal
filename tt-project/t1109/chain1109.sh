#!/bin/bash
# t1109 chain: blx04 broker jobs of run1109.sh <commit> <label> (600 s, preemptable) until the label's plan is kept:
# at most T1109_MAXJOBS (2) jobs a label and 10 over all labels (8 jobs and 2 retries). A job that kept only part of
# its plan (exit 7) is followed by one more that renders the rest (one clip a job). A job cancelled or expired in
# the queue never started and is no try; a job that found the driver not ready (exit 3) is no try either.
# After each job post1109.py exports the kept clips (crf 17) and cuts their strips; it runs no measure.
# Launched by sweep1109.sh (ttp detach --idle-ok "waits on the blx04 broker" sweep1109 -- bash sweep1109.sh ...).
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1109; P=/home/smarton/fasth3/tt-metal/tt-project
OUT=/home/smarton/fasth3/private/fine-noise/repaint-ltx-rt
SHA=${1:?commit}; LABEL=${2:?label}; N=chain1109-$LABEL; MAXJOBS=${T1109_MAXJOBS:-2}; CAP=10
export FH_URGENT_TASK=t1109
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M" $D/$N.jobs
[ ! -s $D/$N.results ] || echo "relaunch $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; touch $D/$N.jobs; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
state() { echo "$(ls $R/out/$LABEL/*.json 2>/dev/null | grep -c . || true) clips kept"; }
ran() { sort -u $D/$N.ran 2>/dev/null | grep -c . || true; }
ran_all() { cat $D/chain1109-*.ran 2>/dev/null | sort -u | grep -c . || true; }
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
running_id() { tt-device-mcp status 2>/dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } r && $1 ~ /^[0-9]+$/ { print $1; exit }'; }
place() { tt-device-mcp status 2>/dev/null | awk -v id="$1" '/^QUEUED/ { q = 1; next } /^RECENT/ { q = 0 } q && $2 == id { print $1; f = 1; exit } END { if (!f) print "0 (running or ended)" }'; }
risk() {  # what could stop a job's clips fitting, by label
  case $LABEL in
    hf | lx) echo "What could stop its clips fitting: the adapter's cached device weights not loading as a cache hit (the driver then stops at once: nothing is converted, nothing written), the first clips' compile without a warm-up; the driver stops starting clips at 530 s and the rest goes to one more job" ;;
    *) echo "What could stop two clips fitting: the LoRA fuse in memory at load (30-100 s), device weights built without the cache (up to about 250 s), the first clip's compile (about 45 s); the driver stops starting clips at 530 s and the rest goes to one more job" ;;
  esac
}
submit() {  # the submit script, and a note the moment the broker has the job
  local out rc=0 id
  out=$($D/blx04-submit.sh "$1" 2>&1) || rc=$?
  printf '%s\n' "$out"
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  [ -z "$id" ] || ttp note "task #1109 sweep: blx04 job $id ($LABEL, ltx-rt ${SHA:0:12}) submitted $(now), place $(place "$id") in line, 600 s preemptable. $(risk)" >> $D/$N.log 2>&1 || true
  return $rc
}
post() {  # export and strips of what the label has kept so far (CPU; one at a time through fasth3-cpu)
  (cd $R/tmp && $P/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I $D/post1109.py $LABEL) >> $D/$N.post.log 2>&1 || echo "post rc=$? $(now)" >> $D/$N.post.log
  local c=$OUT/clips/dddd-1344-c1-s42.mp4
  if [ -e $c ] && [ ! -e $R/out/step0.notified ]; then
    touch $R/out/step0.notified
    ttp note "task #1109 step 0: the case-1 seed 42 dddd clip (Mystic 0.25, 4 forwards all dense, 1344x768, 10 s, crf 17) is at $c" >> $D/$N.log 2>&1 || true
    ttp notify --severity normal "task #1109 step 0: the case-1 seed 42 dddd clip for the five-way page (Mystic 0.25, start + last frame, 4 forwards all dense, 1344x768, 10 s, crf 17): $c" >> $D/$N.log 2>&1 || true
  fi
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; FAIL=11; exit 0; }
  sleep 120; done
k=$(cut -f1 $CHAIN_STATE 2>/dev/null | grep -E "^$LABEL\.[0-9]+$" | sort -u | grep -c . || true); k=${k:-0}
# a key a stop left without its end is taken up again by chain_job, not submitted twice
case "$(tail -1 $CHAIN_STATE 2>/dev/null | cut -f2)" in job | pending) k=$((k - 1)) ;; esac
spec=$D/spec-$LABEL.txt
printf 'ID=t1109-%s\nTASK=t1109\nCONFIG=t1109-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1109.sh %s %s\n' \
  $LABEL $LABEL $R $P/t636/env636.yaml $D "$SHA" $LABEL > $spec.tmp && mv $spec.tmp $spec
while :; do
  [ "$(ran)" -lt "$MAXJOBS" ] || { say "job cap $MAXJOBS of $LABEL reached: $(state)"; FAIL=16; break; }
  [ "$(ran_all)" -lt "$CAP" ] || { say "job cap $CAP of the task reached: $(state)"; FAIL=17; break; }
  CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0; t=0
  while [ $t -lt 30 ]; do  # one job that starts; a cancel or an expiry in the queue is no try
    t=$((t + 1)); k=$((k + 1))
    bash $D/run1109.sh "$SHA" $LABEL check >> $D/$N.log 2>&1 || { say "$LABEL.$k input check failed (nothing submitted): $(tail -1 $D/$N.log)"; FAIL=13; exit 0; }
    rc=0; chain_job $LABEL.$k submit $spec < /dev/null || rc=$?
    L=; [ -z "$CHAIN_JOB_ID" ] || L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
    if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
      hold=$(running_id); n=0
      say "$LABEL.$k job=$CHAIN_JOB_ID cancelled in the queue (no try); waits for job ${hold:-none} to end"
      while [ -n "$hold" ] && [ "$(running_id)" = "$hold" ] && [ $n -lt 90 ]; do n=$((n + 1)); sleep 60; done
      continue
    fi
    if [ "$CHAIN_JOB_STATUS" = expired ]; then say "$LABEL.$k job=$CHAIN_JOB_ID expired in the queue with a host reboot (no try)"; continue; fi
    if [ "$CHAIN_JOB_EXIT" = 3 ] && [ -n "$L" ] && grep -aq 'is not ready' "$L"; then
      say "$LABEL.$k job=$CHAIN_JOB_ID started before the driver was ready (no try): resubmitted when it is"
      ttp note "task #1109 sweep: blx04 job $CHAIN_JOB_ID ($LABEL) started before the driver was ready and ended in seconds (no try); resubmitted the moment the driver is ready" >> $D/$N.log 2>&1 || true
      n=0; until grep -q '^# READY1109' $D/drive_t1109.py 2>/dev/null || [ $n -ge 160 ]; do n=$((n + 1)); sleep 15; done
      continue
    fi
    started=1; break
  done
  [ $started = 1 ] || { say "$LABEL: no job started in $t submits"; FAIL=12; break; }
  [ -n "$CHAIN_JOB_ID" ] || { say "$LABEL.$k: no job id (rc=$rc): chain stops"; FAIL=12; break; }
  new=1; grep -qx "$CHAIN_JOB_ID" $D/$N.ran 2>/dev/null && new=0
  echo "$CHAIN_JOB_ID" >> $D/$N.ran
  if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 5 || echo 120)); then
    printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
    say "device fault after our job $CHAIN_JOB_ID: stopped, no retry"
    ttp progress report failure --key t1109-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
    FAIL=99; exit 0
  fi
  why=; [ ! -s $R/out/$LABEL/stopped ] || why=" ($(head -c 300 $R/out/$LABEL/stopped | tr '\n' ' '))"
  if [ $new = 1 ]; then
    say "$LABEL.$k job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04: $(state)$why"
    ttp note "task #1109 sweep: blx04 job $CHAIN_JOB_ID ($LABEL; job $(ran_all) of 10 at most) ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): $(state)$why" >> $D/$N.log 2>&1 || true
    r=failure; { [ "$CHAIN_JOB_EXIT" = 0 ] || [ "$CHAIN_JOB_EXIT" = 7 ]; } && r=result
    ttp progress report $r --key t1109-$LABEL-$k "blx04 job $CHAIN_JOB_ID: exit=$CHAIN_JOB_EXIT status=$CHAIN_JOB_STATUS $(state)" >> $D/$N.log 2>&1 || true
  fi
  post &
  [ "$CHAIN_JOB_EXIT" != 0 ] || break
  if [ "$CHAIN_JOB_EXIT" = 7 ]; then say "job $CHAIN_JOB_ID kept part of its plan: one more job renders the rest if a job is left"; continue; fi
  # not the change's failure: a user's job took the box, or a kill: one retry
  if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; then
    say "job $CHAIN_JOB_ID ended by a preempt or a kill (status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT): retried once if a job is left"
    sleep 120  # users go first: the next job waits its turn
    continue
  fi
  FAIL=1; say "job $CHAIN_JOB_ID ended ${CHAIN_JOB_EXIT:-unsubmitted}: chain stops, no retry"; break
done
touch $D/$N.jobs  # the next label's chain may submit; the exports go on beside it
wait
touch $R/out/post-$LABEL.done
say "chain done fail=$FAIL jobs=$(ran): $(state)"
