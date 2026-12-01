#!/bin/bash
# t1105 chain: ONE blx04 broker job of run1105.sh <commit> <label> (600 s, preemptable), then the CPU step (export,
# measures: cpu1105.sh). A second job only as the one retry of a job a user's job or a kill ended. A job cancelled or
# expired in the queue never started and is no try. Over every launch of this task: 7 jobs at most (6 and one retry; coordinator update 11:55 PST).
# Launch: ttp detach chain1105-<label>-<tag> --idle-ok "waits on the blx04 broker" -- bash chain1105.sh <commit> <label> <tag>
# Made from tt-project/t1104/chain1104.sh.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1105; P=/home/smarton/fasth3/tt-metal/tt-project
SHA=${1:?commit}; LABEL=${2:?label}; TAG=${3:-a}; N=chain1105-$LABEL-$TAG; MAXJOBS=7
export FH_URGENT_TASK=t1105
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
[ ! -s $D/$N.results ] || echo "relaunch $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
OUTD=$R/out; OF=33; case $LABEL in r*) OUTD=$R/out-landed; OF=2 ;; esac  # r labels: the reference arm clips on the landed commit, no CPU step
state() { echo "$(ls $OUTD/*-${LABEL#?}-c*.ok 2>/dev/null | grep -c . || true) clips of $OF kept at ${LABEL#?}x768"; }
ran_all() { cat $D/chain1105-*.ran 2>/dev/null | sort -u | grep -c . || true; }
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
  [ -z "$id" ] || ttp note "task #1105 two-pass seeds: blx04 job $id ($LABEL, commit ${SHA:0:12}) submitted $(now), 600 s, preemptable" >> $D/$N.log 2>&1 || true
  return $rc
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; FAIL=11; exit 0; }
  sleep 120; done
t=$(grep -cE "^$LABEL$TAG\.[0-9]+[[:space:]]+end[[:space:]]" $CHAIN_STATE 2>/dev/null || true); t=${t:-0}
spec=$D/spec-$LABEL.txt
printf 'ID=t1105-%s\nTASK=t1105\nCONFIG=t1105-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1105.sh %s %s\n' \
  $LABEL $LABEL $R $P/t636/env636.yaml $D "$SHA" $LABEL > $spec.tmp && mv $spec.tmp $spec
mine=0
while :; do
  j=$(ran_all)
  [ "$j" -lt "$MAXJOBS" ] || { say "job cap $MAXJOBS reached: $(state)"; FAIL=16; break; }
  [ $mine -lt 2 ] || { say "this launch ran its job and its one retry: $(state)"; FAIL=17; break; }
  CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0
  while [ $t -lt 30 ]; do  # one job that starts; a cancel or an expiry in the queue is no try
    t=$((t + 1))
    bash $D/run1105.sh "$SHA" $LABEL check >> $D/$N.log 2>&1 || { say "$LABEL.$t input check failed (nothing submitted): $(tail -1 $D/$N.log)"; FAIL=13; exit 0; }
    rc=0; chain_job $LABEL$TAG.$t submit $spec < /dev/null || rc=$?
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
  echo "$CHAIN_JOB_ID" >> $D/$N.ran; mine=$((mine + 1))
  if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
    printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
    say "device fault after our job $CHAIN_JOB_ID: stopped, no retry"
    ttp progress report failure --key t1105-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
    FAIL=99; break
  fi
  if [ $new = 1 ]; then
    say "$LABEL.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04: $(state)"
    ttp note "task #1105 two-pass seeds: blx04 job $CHAIN_JOB_ID ($LABEL; job $(ran_all) of this task, 7 at most) ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): $(state)" >> $D/$N.log 2>&1 || true
    k=failure; { [ "$CHAIN_JOB_EXIT" = 0 ] || [ "$CHAIN_JOB_EXIT" = 7 ]; } && k=result
    ttp progress report $k --key t1105-$LABEL$TAG-$t "blx04 job $CHAIN_JOB_ID: exit=$CHAIN_JOB_EXIT status=$CHAIN_JOB_STATUS $(state)" >> $D/$N.log 2>&1 || true
  fi
  [ "$CHAIN_JOB_EXIT" != 0 ] || break
  # not the change's failure: a user's job took the box, or a kill: one retry
  if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; then
    say "job $CHAIN_JOB_ID ended by a preempt or a kill (status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT): retried once if a job is left"
    sleep 120  # users go first: the next job waits its turn
    continue
  fi
  FAIL=1; say "job $CHAIN_JOB_ID ended ${CHAIN_JOB_EXIT:-unsubmitted}: chain stops, no retry"; break
done
say "jobs done fail=$FAIL jobs=$(ran_all): $(state)"
# the CPU step: whatever clips the job kept are exported and measured (the reference pair first)
if [ "${LABEL#c}" != "$LABEL" ] && [ -x $D/cpu1105.sh ] && ls $R/out/*.ok > /dev/null 2>&1; then
  crc=0; bash $D/cpu1105.sh >> $D/$N.cpu.log 2>&1 || crc=$?
  say "cpu step rc=$crc"
  [ $crc = 0 ] || [ $FAIL != 0 ] || FAIL=21
fi
say "chain done fail=$FAIL"
