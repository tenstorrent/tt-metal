#!/bin/bash
# t1100 chain: ONE blx04 broker job of run1100.sh (600 s, preemptable, one model load): task 1094's second pass at
# 1344x768 on the four plainly interpolated latents (bicubic and trilinear; hedgehog seed 42, alley seed 6), the
# first render a warm-up that is not kept. The four up-*.safetensors files exist before the launch (plain1100.py).
# A second job only as the one retry of a job that ended without its four clips by no fault of the recipe (a preempt
# for a user's job, a kill, the clock); it renders only what is missing. A job cancelled or expired in the queue never
# started and is no try. After this job nothing further is rendered in this task.
# The CPU worker (cpu1100.sh) does the export and the measures; this chain only submits and waits.
# Launch: ttp detach chain1100 --idle-ok "waits on the blx04 broker" -- bash chain1100.sh <commit>
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1100; P=/home/smarton/fasth3/tt-metal/tt-project
SHA=${1:?commit}; N=${2:-chain1100}; MAXJOBS=2
export FH_URGENT_TASK=t1100
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
[ ! -s $D/$N.results ] || echo "relaunch $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
O=$R/out/${SHA:0:12}-v1tm025
state() { echo "clips $(ls $O/2p-bic-fl-c4-s42.ok $O/2p-tri-fl-c4-s42.ok $O/2p-bic-fl-ca-s6.ok $O/2p-tri-fl-ca-s6.ok 2>/dev/null | grep -c . || true) of 4"; }
all_four() { [ -e $O/2p-bic-fl-c4-s42.ok ] && [ -e $O/2p-tri-fl-c4-s42.ok ] && [ -e $O/2p-bic-fl-ca-s6.ok ] && [ -e $O/2p-tri-fl-ca-s6.ok ]; }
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
  [ -z "$id" ] || ttp note "task #1100 plain upscale: blx04 job $id ($WHAT) submitted $(now), 600 s, preemptable" >> $D/$N.log 2>&1 || true
  return $rc
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; FAIL=11; exit 0; }
  sleep 120; done
for LABEL in p2; do
  WHAT="pass 2 at 1344x768 on 4 plainly interpolated latents, 3 lcm forwards each, dense"
  ! all_four || continue
  # a relaunch starts after the steps that already ended
  t=$(grep -cE "^$LABEL\.[0-9]+[[:space:]]+end[[:space:]]" $CHAIN_STATE 2>/dev/null || true); t=${t:-0}
  spec=$D/spec-$LABEL.txt
  printf 'ID=t1100-%s\nTASK=t1100\nCONFIG=t1100-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1100.sh %s %s\n' \
    $LABEL $LABEL $R $P/t636/env636.yaml $D "$SHA" $LABEL > $spec.tmp && mv $spec.tmp $spec
  while ! all_four; do
    j=$(ran_all)
    [ "$j" -lt "$MAXJOBS" ] || { say "job cap $MAXJOBS reached without all four clips: $(state)"; FAIL=16; break 2; }
    CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0
    while [ $t -lt 30 ]; do  # one job that starts; a cancel or an expiry in the queue is no try
      t=$((t + 1))
      bash $D/run1100.sh "$SHA" $LABEL check >> $D/$N.log 2>&1 || { say "$LABEL.$t input check failed (nothing submitted): $(tail -1 $D/$N.log)"; FAIL=13; exit 0; }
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
    echo "$CHAIN_JOB_ID" >> $D/$N.ran
    if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
      say "device fault after our job $CHAIN_JOB_ID: stopped, no retry"
      ttp progress report failure --key t1100-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
      FAIL=99; exit 0
    fi
    marker=$(cd $O 2>/dev/null && for f in done idle stopped; do [ -e $f ] && echo "$f: $(head -1 $f | cut -c1-140)"; done | head -1) || true
    if [ $new = 1 ]; then
      say "$LABEL.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04: $(state)"
      ttp note "task #1100 plain upscale: blx04 job $CHAIN_JOB_ID ($WHAT; job $(ran_all), 2 at most) ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): $(state). Driver marker: ${marker:-none}" >> $D/$N.log 2>&1 || true
      k=failure; { [ "$CHAIN_JOB_EXIT" = 0 ] || [ "$CHAIN_JOB_EXIT" = 7 ]; } && k=result
      ttp progress report $k --key t1100-$LABEL-$t "blx04 job $CHAIN_JOB_ID: exit=$CHAIN_JOB_EXIT status=$CHAIN_JOB_STATUS $(state)" >> $D/$N.log 2>&1 || true
    fi
    ! all_four || break
    # the job ended without its four clips. Not the recipe's: a user's job took the box, a kill, or the clock: one retry
    if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ] || [ "$CHAIN_JOB_EXIT" = 7 ] || { [ "$CHAIN_JOB_EXIT" = 0 ] && [ -e $O/stopped ]; }; then
      say "job $CHAIN_JOB_ID ended without all four clips (status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT, ${marker:-no marker}): retried once if a job is left"
      [ "$CHAIN_JOB_EXIT" = 7 ] || [ "$CHAIN_JOB_EXIT" = 0 ] || sleep 120  # users go first: the next job waits its turn
      continue
    fi
    FAIL=1; say "job $CHAIN_JOB_ID ended ${CHAIN_JOB_EXIT:-unsubmitted} without all four clips (${marker:-no marker}): chain stops, no retry"; break 2
  done
done
say "chain done fail=$FAIL jobs=$(ran_all): $(state)"
