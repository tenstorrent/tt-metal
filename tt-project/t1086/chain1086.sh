#!/bin/bash
# t1086 chain (from t1081's chain1081.sh): the blx04 broker jobs of run1086.sh, label `all`, at most <max jobs> jobs
# that ran (3: the task's cap, 30 box-minutes in all). A job that ends with exit 7 (out of time, or a user's job
# took the box) is resumed from its clips by the next job.
#   chain1086.sh <commit> [name] [max jobs]
#   launched with: ttp detach <name> --idle-ok "waits on the blx04 broker" -- ...
# Before every submit: run1086.sh's input checks on the host (no job may die on a missing input). After every job:
# one line in <name>.results, a progress note with the speed lines of note1086.py (speed only; the measures run
# after the chain, not beside a timed clip), then export1086.py through fasth3-cpu: the job's raw frames become
# crc-checked lossless copies and are freed, before the next submit, so no CPU work of ours runs beside a timed job.
# Results: <name>.results (one line a job, PST); <name>.done holds the exit code when the chain ends
# (0: all 15 clips; 7: clips missing at the job cap; else failed).
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1086; P=/home/smarton/fasth3/tt-metal/tt-project
SHA=${1:?commit}; N=${2:-chain1086}; MAXJOBS=${3:-3}
[ "$MAXJOBS" -le 3 ] || { echo "max jobs $MAXJOBS over 3"; exit 2; }
export FH_URGENT_TASK=t1086
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
[ ! -s $D/$N.results ] || echo "relaunch $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
clips() { ls $1/*.mp4 2>/dev/null | grep -vc tmp || true; }
ran_all() { sort -u $D/$N.ran 2>/dev/null | grep -c . || true; }
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; FAIL=11; exit 0; }
  sleep 120; done
running_id() { tt-device-mcp status 2>/dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } r && $1 ~ /^[0-9]+$/ { print $1; exit }'; }
LABEL=all; O=$R/out/${SHA:0:12}-$LABEL; t=0
spec=$D/spec-$LABEL.txt
printf 'ID=t1086-%s\nTASK=t1086\nCONFIG=t1086-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1086.sh %s %s\n' \
  $LABEL $LABEL $R $P/t636/env636.yaml $D "$SHA" $LABEL > $spec.tmp && mv $spec.tmp $spec
while [ ! -e $O/done ]; do
  [ "$(ran_all)" -lt "$MAXJOBS" ] || { say "job cap $MAXJOBS reached with $(clips $O) clips"; FAIL=7; break; }
  CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0
  while [ $t -lt 30 ]; do  # one job that starts; a cancel or an expiry in the queue is no try
    t=$((t + 1))
    bash $D/run1086.sh "$SHA" $LABEL check >> $D/$N.log 2>&1 || { say "$LABEL.$t input check failed (nothing submitted): $(tail -2 $D/$N.log | head -1)"; FAIL=13; exit 0; }
    rc=0; chain_job $LABEL.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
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
  [ $started = 1 ] || { say "$LABEL: no job started in $t submits"; FAIL=12; break; }
  [ -n "$CHAIN_JOB_ID" ] || { say "$LABEL.$t: no job id (rc=$rc): chain stops"; FAIL=12; break; }
  new=1; grep -qx "$CHAIN_JOB_ID" $D/$N.ran 2>/dev/null && new=0
  echo "$CHAIN_JOB_ID" >> $D/$N.ran
  if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
    printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
    ttp progress report failure --key t1086-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
    FAIL=99; exit 0
  fi
  c=$(clips $O)
  if [ $new = 1 ]; then
    say "$LABEL.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc clips=$c box=blx04"
    T=$(timeout 120 python3 -I $D/note1086.py $O 2>> $D/$N.log) || T="(no speed lines: note1086.py failed, see $D/$N.log)"
    ttp note "t1086 shimmer, blx04 job $CHAIN_JOB_ID (ltx-rt ${SHA:0:12}, Mystic 0.25, 10 s start + last-frame clips, prompt reuse off) ended $(now), exit $CHAIN_JOB_EXIT, $c of 15 clips in $O. Speed only, shimmer and background follow. $T" >> $D/$N.log 2>&1 || true
    k=failure; { [ "$CHAIN_JOB_EXIT" = 0 ] || [ "$CHAIN_JOB_EXIT" = 7 ]; } && k=result
    ttp progress report $k --key t1086-$LABEL-$t "blx04 job $CHAIN_JOB_ID (shimmer, dense against ddds at ${SHA:0:12}): exit=$CHAIN_JOB_EXIT status=$CHAIN_JOB_STATUS clips=$c of 15" || true
  fi
  x=0; $P/harness/bin/fasth3-cpu python3 -I $D/export1086.py $O $R/exports >> $D/$N.log 2>&1 || x=$?
  say "$LABEL.$t lossless copies rc=$x: $(tail -1 $D/$N.log)"
  [ $x = 0 ] || { FAIL=14; say "a lossless copy did not match its raw frames (raw kept): chain stops"; break; }
  [ "$CHAIN_JOB_EXIT" = 0 ] && continue
  if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ] || [ "$CHAIN_JOB_EXIT" = 7 ]; then
    [ "$CHAIN_JOB_EXIT" = 7 ] || sleep 120  # a user's job took the box (users go first): the next job waits its turn
    continue
  fi
  FAIL=1; say "job $CHAIN_JOB_ID ended ${CHAIN_JOB_EXIT:-unsubmitted}: chain stops"; break
done
say "chain done fail=$FAIL jobs=$(ran_all) clips=$(clips $O)"
