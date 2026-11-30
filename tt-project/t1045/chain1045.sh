#!/bin/bash
# t1045 chain (from t1037's chain1037.sh): the same-resolution refine pass on blx04, one label a chain.
#   chain1045.sh <commit> [label: dense (default) | served] [most jobs, default 2]
#   launched with: ttp detach chain1045 --idle-ok "waits on the blx04 broker" -- bash .../chain1045.sh <commit>
# One blx04 broker job (run1045.sh, 600 s, preemptable) renders the label's clips; a second one only when the first
# ended with exit 7 (out of time, or a user's job took the box): it resumes at the first clip not on disk. Before
# every submit: run1045.sh's input checks on the host. Then post1045.py numbers when it is there (CPU, through
# fasth3-cpu). Results: chain1045[-<label>].results (one line a step, PST); chain1045[-<label>].done holds the exit
# code when the chain ends.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1045; P=/home/smarton/fasth3/tt-metal/tt-project
SHA=${1:?commit}; LABEL=${2:-dense}; MOST=${3:-2}; N=chain1045; [ $LABEL = dense ] || N=chain1045-$LABEL
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
export FH_URGENT_TASK=t1045
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=2
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
prog() { ttp obligation progress o278 "t1045 same-resolution refine: $* $(now); rows: $D/$N.results" >> $D/$N.log 2>&1 || true; }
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
O=$R/out/${SHA:0:12}
KEY=$LABEL
spec=$D/spec-$LABEL.txt
printf 'ID=t1045-%s\nTASK=t1045\nCONFIG=t1045-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1045.sh %s %s\n' \
  $LABEL $LABEL $R $P/t636/env636.yaml $D "$SHA" $LABEL > $spec
ran=0; t=0; CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=
while [ $ran -lt $MOST ] && [ $t -lt 30 ]; do
  t=$((t + 1))
  bash $D/run1045.sh "$SHA" $LABEL check >> $D/$N.log 2>&1 || { say "$KEY.$t input check failed (nothing submitted): $(tail -2 $D/$N.log | head -1)"; FAIL=13; exit 0; }
  grep -q "^$KEY.$t	" "$CHAIN_STATE" 2>/dev/null || prog "submitting blx04 job $KEY.$t"
  rc=0; chain_job $KEY.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
  L=; [ -z "$CHAIN_JOB_ID" ] || L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
  if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
    hold=$(running_id) || true; n=0
    say "$KEY.$t job=$CHAIN_JOB_ID cancelled in the queue (no try); waits for job ${hold:-none} to end"
    while [ -n "$hold" ] && [ "$(running_id)" = "$hold" ] && [ $n -lt 90 ]; do n=$((n + 1)); sleep 60; done
    continue
  fi
  if [ "$CHAIN_JOB_STATUS" = expired ]; then say "$KEY.$t job=$CHAIN_JOB_ID expired in the queue with a host reboot (no try)"; continue; fi
  [ -n "$CHAIN_JOB_ID" ] || { say "$KEY.$t no job (rc=$rc): every submission was refused or the submit's outcome is unknown"; break; }
  ran=$((ran + 1))
  if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
    printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
    ttp progress report failure --key t1045-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
    FAIL=99; exit 0
  fi
  say "$KEY.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc clips=$(ls $O/*.mp4 2>/dev/null | grep -vc tmp) box=blx04 $(tail -3 $O/batch-$LABEL/run.log 2>/dev/null | grep -m1 '^\[t1045\] rc=' | cut -c1-200)"
  prog "blx04 job $CHAIN_JOB_ID ($LABEL) ended exit=$CHAIN_JOB_EXIT"
  [ "$CHAIN_JOB_EXIT" = 0 ] && break
  [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ] || [ "$CHAIN_JOB_EXIT" = 7 ] || break
  [ "$CHAIN_JOB_EXIT" = 7 ] || sleep 120  # a user's job took the box (users go first): the next try waits its turn and resumes
done
k=failure; [ "$CHAIN_JOB_EXIT" = 0 ] && k=result
ttp progress report $k --key t1045-$LABEL "blx04 job $CHAIN_JOB_ID ($LABEL clips of the same-resolution refine at ${SHA:0:12}): exit=$CHAIN_JOB_EXIT status=$CHAIN_JOB_STATUS" || true
[ "$CHAIN_JOB_EXIT" = 0 ] || { FAIL=1; say "$LABEL ended ${CHAIN_JOB_EXIT:-unsubmitted} after $ran jobs"; }
# the numbers of the finished clips (CPU, one process, 4 threads)
if [ -r $D/post1045.py ]; then
  rows=$($P/harness/bin/fasth3-cpu $PY $D/post1045.py numbers 2>> $D/$N.log | tee -a $D/$N.log | sed -n 's/^ROWS: //p' | tail -1) || true
  say "post rows: ${rows:-none (post failed: see $N.log)}"
else
  say "post1045.py not there: numbers not measured"
fi
say "chain done fail=$FAIL"
