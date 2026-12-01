#!/bin/bash
# t1101 chain: at most 3 blx04 broker jobs of run1101.sh (600 s each, preemptable, one model load each) plus one retry:
#   p1  the 8 first passes (4 arms x hedgehog seed 42, alley seed 6), queued at once
#   b   the 14 second passes on the plain upscales, once cpu1101.sh has written the 8 up-b-* files (skipped on plain.skip)
#   lh  only when job b is skipped (plain.skip) and so leaves its place: the hedgehog's 7 second passes on the learned
#       upscales, as soon as the hedgehog's 4 up-l-* files exist, so the first numbers do not wait for the alley's
#   l   the second passes on the learned upscales still missing, once the 8 up-l-* files exist (skipped on
#       learned.skip); this job also renders what job b left (the clock, a preempt), so a short job b costs no job
# The one retry is for a job that ended short by no fault of the recipe (a preempt for a user's job, a kill, the clock);
# it renders only what is missing. A job cancelled or expired in the queue never started and is no try.
# The file chain.stop in this folder stops the chain before its next submit (the task's stop condition).
# The CPU worker (cpu1101.sh) does the upscales, the export and the measures; this chain only submits and waits.
# Launch: ttp detach chain1101 --idle-ok "waits on the blx04 broker" -- bash chain1101.sh <commit>
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1101; P=/home/smarton/fasth3/tt-metal/tt-project
SHA=${1:?commit}; N=${2:-chain1101}; MAXJOBS=4
export FH_URGENT_TASK=t1101
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
[ ! -s $D/$N.results ] || echo "relaunch $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
O=$R/out/${SHA:0:12}-v1tm025
cnt() { ls $O/$1 2>/dev/null | grep -c . || true; }
state() { echo "first passes $(cnt 'p1-*.safetensors') of 8, plain clips $(cnt '2p-b-*.ok') of 14, learned clips $(cnt '2p-l-*.ok') of 14"; }
b_done() { [ -e $D/plain.skip ] || [ "$(cnt '2p-b-*.ok')" -ge 14 ]; }
l_done() { [ -e $D/learned.skip ] || [ "$(cnt '2p-l-*.ok')" -ge 14 ]; }
lh_skip() { [ ! -e $D/plain.skip ] || [ -e $D/learned.skip ] || [ "$(cnt '2p-b-*.ok')" != 0 ] || grep -qE '^b\.[0-9]+[[:space:]]' $CHAIN_STATE 2>/dev/null || [ "$(cnt 'up-l-*.safetensors')" -ge 8 ]; }
complete() { case $1 in p1) [ "$(cnt 'p1-*.safetensors')" -ge 8 ];; b) b_done;; lh) lh_skip || [ "$(cnt '2p-l-*-fl-c4-s42.ok')" -ge 7 ];; l) l_done && b_done;; esac; }
ran_all() { sort -u $D/$N.ran 2>/dev/null | grep -c . || true; }
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
running_id() { tt-device-mcp status 2>/dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } r && $1 ~ /^[0-9]+$/ { print $1; exit }'; }
submit() {  # the submit script, and a note the moment the broker has the job
  local out rc=0 id
  out=$($D/blx04-submit.sh "$1" 2>&1) || rc=$?
  printf '%s\n' "$out"
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  [ -z "$id" ] || ttp note "task #1101 two-pass short recipe: blx04 job $id ($WHAT) submitted $(now), 600 s, preemptable" >> $D/$N.log 2>&1 || true
  return $rc
}
wait_ups() {  # $1 = upscale kind (b or l), $2 = its skip marker, $3 = minutes at most, $4 = files wanted, $5 = their pattern
  local n=0
  until [ "$(cnt "${5:-up-$1-*.safetensors}")" -ge ${4:-8} ] || [ -e "$2" ]; do
    n=$((n + 1)); [ $n -le $(($3 * 3)) ] || return 1
    [ ! -e $D/cpu1101.done ] || [ "$(cat $D/cpu1101.done)" = 0 ] || return 1
    sleep 20
  done
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; FAIL=11; exit 0; }
  sleep 120; done
for STAGE in p1 b lh l; do
  case $STAGE in
    b) wait_ups b $D/plain.skip 40 || { say "the plain upscales are not all there 40 min after the first passes ($(cnt 'up-b-*.safetensors') of 8): chain stops"; FAIL=14; break; }
       [ ! -e $D/plain.skip ] || say "plain.skip: no further plain second pass ($(cat $D/plain.skip | head -1 | cut -c1-160))";;
    lh) lh_skip || wait_ups l $D/learned.skip 120 4 'up-l-*-fl-c4-s42.safetensors' || { say "the hedgehog's learned upscales are not all there after 120 min ($(cnt 'up-l-*-fl-c4-s42.safetensors') of 4): chain stops"; FAIL=15; break; };;
    l) wait_ups l $D/learned.skip 200 || { say "the learned upscales are not all there after 200 min ($(cnt 'up-l-*.safetensors') of 8): chain stops"; FAIL=15; break; }
       [ ! -e $D/learned.skip ] || say "learned.skip: no learned second pass ($(cat $D/learned.skip | head -1 | cut -c1-160))";;
  esac
  ! complete $STAGE || continue
  while ! complete $STAGE; do
    LABEL=$STAGE; [ $STAGE != lh ] || LABEL=l
    [ $STAGE != l ] || [ ! -e $D/learned.skip ] || LABEL=b  # only plain leftovers are left
    case $LABEL in
      p1) WHAT="8 first passes: 4 lcm forwards at 896x512, 736x416 and 640x480, 8 at 640x480; hedgehog seed 42 and alley seed 6; dense";;
      b) WHAT="second passes at 3 and 2 lcm forwards on the plain upscales, 1344x768 and 1024x768, dense; $(cnt '2p-b-*.ok') of 14 done";;
      l) WHAT="second passes at 3 and 2 lcm forwards on the learned upscales ($(cnt 'up-l-*.safetensors') of 8 written), 1344x768 and 1024x768, dense, then any plain clip still missing; $(cnt '2p-l-*.ok') of 14 done";;
    esac
    # a relaunch starts after the steps that already ended
    t=$(grep -cE "^$LABEL\.[0-9]+[[:space:]]+end[[:space:]]" $CHAIN_STATE 2>/dev/null || true); t=${t:-0}
    spec=$D/spec-$LABEL.txt
    printf 'ID=t1101-%s\nTASK=t1101\nCONFIG=t1101-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1101.sh %s %s\n' \
      $LABEL $LABEL $R $P/t636/env636.yaml $D "$SHA" $LABEL > $spec.tmp && mv $spec.tmp $spec
    j=$(ran_all)
    [ "$j" -lt "$MAXJOBS" ] || { say "job cap $MAXJOBS reached: $(state)"; FAIL=16; break 2; }
    [ ! -e $D/chain.stop ] || { say "chain.stop: nothing further is submitted ($(head -1 $D/chain.stop | cut -c1-160)): $(state)"; FAIL=17; break 2; }
    CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0; t0=$t
    while [ $t -lt $((t0 + 30)) ]; do  # one job that starts; a cancel or an expiry in the queue is no try
      t=$((t + 1))
      bash $D/run1101.sh "$SHA" $LABEL check >> $D/$N.log 2>&1 || { say "$LABEL.$t input check failed (nothing submitted): $(tail -1 $D/$N.log)"; FAIL=13; exit 0; }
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
    [ $started = 1 ] || { say "$LABEL: no job started in $((t - t0)) submits"; FAIL=12; break 2; }
    [ -n "$CHAIN_JOB_ID" ] || { say "$LABEL.$t: no job id (rc=$rc): chain stops"; FAIL=12; break 2; }
    new=1; grep -qx "$CHAIN_JOB_ID" $D/$N.ran 2>/dev/null && new=0
    echo "$CHAIN_JOB_ID" >> $D/$N.ran
    if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
      say "device fault after our job $CHAIN_JOB_ID: stopped, no retry"
      ttp progress report failure --key t1101-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
      FAIL=99; exit 0
    fi
    # '|| true': the loop's last test fails when the folder has no 'stopped' file, and under set -e with pipefail that
    # ended the chain right after job 928 (08:49 PST 12-01), before its note and before stage b
    marker=$(cd $O 2>/dev/null && for f in done idle stopped; do [ ! -e $f ] || echo "$f: $(head -1 $f | cut -c1-140)"; done | head -1) || true
    if [ $new = 1 ]; then
      say "$LABEL.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04: $(state)"
      echo "$LABEL $CHAIN_JOB_ID $CHAIN_JOB_EXIT $CHAIN_JOB_STATUS $(now)" >> $D/$N.jobs
      ttp note "task #1101 two-pass short recipe: blx04 job $CHAIN_JOB_ID (group $LABEL; job $(ran_all), 4 at most) ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): $(state). Driver marker: ${marker:-none}" >> $D/$N.log 2>&1 || true
      k=failure; { [ "$CHAIN_JOB_EXIT" = 0 ] || [ "$CHAIN_JOB_EXIT" = 7 ]; } && k=result
      ttp progress report $k --key t1101-$LABEL-$t "blx04 job $CHAIN_JOB_ID: exit=$CHAIN_JOB_EXIT status=$CHAIN_JOB_STATUS $(state)" >> $D/$N.log 2>&1 || true
    fi
    ! complete $STAGE || break
    # the job ended short. Not the recipe's: a user's job took the box, a kill, or the clock
    if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ] || [ "$CHAIN_JOB_EXIT" = 7 ] || { [ "$CHAIN_JOB_EXIT" = 0 ] && [ -e $O/stopped ]; }; then
      if [ $STAGE = b ] && [ ! -e $D/learned.skip ] && [ "$(cnt '2p-b-*.ok')" -ge 4 ]; then
        say "job $CHAIN_JOB_ID ended with $(cnt '2p-b-*.ok') of 14 plain clips (status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT, ${marker:-no marker}): the rest rides in the learned job"
        break
      fi
      say "job $CHAIN_JOB_ID ended short (status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT, ${marker:-no marker}; $(state)): retried if a job is left"
      [ "$CHAIN_JOB_EXIT" = 7 ] || [ "$CHAIN_JOB_EXIT" = 0 ] || sleep 120  # users go first: the next job waits its turn
      continue
    fi
    FAIL=1; say "job $CHAIN_JOB_ID ended ${CHAIN_JOB_EXIT:-unsubmitted} short (${marker:-no marker}; $(state)): chain stops, no retry"; break 2
  done
done
say "chain done fail=$FAIL jobs=$(ran_all): $(state)"
