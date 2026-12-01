#!/bin/bash
# t1072 chain (from t1066's chain1066.sh): the blx04 broker jobs of run1072.sh, one label after another, at most
# <max jobs> jobs that ran in all (spec: at most 3). A label that ends with exit 7 (out of time, or a user's job
# took the box) is resumed from its clips in a second pass, after every label has run once.
#   chain1072.sh <commit> [labels] [name] [max jobs]
#   launched with: ttp detach <name> --idle-ok "waits on the blx04 broker" -- ...
# Before every submit: run1072.sh's input checks on the host (no job may die on a missing input). After every job:
# one line in <name>.results and a `result:` note with the stage table of table1072.py (speed only; the quality
# measures run after the chain, not beside a timed clip). A label that fails (not exit 0 or 7) ends the chain.
# Results: <name>.results (one line a job, PST); <name>.done holds the exit code when the chain ends.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1072; P=/home/smarton/fasth3/tt-metal/tt-project
SHA=${1:?commit}; LABELS=${2:-l10 l4}; N=${3:-chain1072}; MAXJOBS=${4:-3}
export FH_URGENT_TASK=t1072
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=4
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
declare -A TRY
for PASS in 1 2; do
  for LABEL in $LABELS; do
    O=$R/out/${SHA:0:12}-$LABEL
    [ ! -e $O/done ] || continue
    [ "$(ran_all)" -lt "$MAXJOBS" ] || { say "job cap $MAXJOBS reached before $LABEL (pass $PASS)"; FAIL=2; break 2; }
    spec=$D/spec-$LABEL.txt
    printf 'ID=t1072-%s\nTASK=t1072\nCONFIG=t1072-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1072.sh %s %s\n' \
      $LABEL $LABEL $R $P/t636/env636.yaml $D "$SHA" $LABEL > $spec
    CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0
    while [ ${TRY[$LABEL]:-0} -lt 30 ]; do  # one job that starts; a cancel or an expiry in the queue is no try
      TRY[$LABEL]=$((${TRY[$LABEL]:-0} + 1)); t=${TRY[$LABEL]}
      bash $D/run1072.sh "$SHA" $LABEL check >> $D/$N.log 2>&1 || { say "$LABEL.$t input check failed (nothing submitted): $(tail -2 $D/$N.log | head -1)"; FAIL=13; exit 0; }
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
    [ $started = 1 ] || { say "$LABEL: no job started in ${TRY[$LABEL]} submits"; FAIL=12; break 2; }
    [ -z "$CHAIN_JOB_ID" ] || echo "$CHAIN_JOB_ID" >> $D/$N.ran
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t1072-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
      FAIL=99; exit 0
    fi
    c=$(clips $O)
    say "$LABEL.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc clips=$c box=blx04"
    T=$(timeout 120 python3 -I $D/table1072.py note $R/out/${SHA:0:12} $LABEL 2>> $D/$N.log) || T="(no stage table: table1072.py failed, see $D/$N.log)"
    ttp note "result: t1072 low-res first forwards on start + last-frame clips, blx04 job $CHAIN_JOB_ID (label $LABEL, commit ${SHA:0:12}, Mystic 0.25, 4 forwards, 1344x768, served Sol switches) ended $(now), exit $CHAIN_JOB_EXIT, $c clips in $O. Speed only, quality measures follow. $T" >> $D/$N.log 2>&1 || true
    ttp obligation progress o350 "t1072: blx04 job $CHAIN_JOB_ID (label $LABEL) ended $(now), exit $CHAIN_JOB_EXIT, $c clips in $O; stage rows in $O/results.jsonl, one line a job in $D/$N.results" >> $D/$N.log 2>&1 || true
    k=failure; [ "$CHAIN_JOB_EXIT" = 0 ] && k=result
    ttp progress report $k --key t1072-$LABEL "blx04 job $CHAIN_JOB_ID ($LABEL, low-res first forwards at ${SHA:0:12}): exit=$CHAIN_JOB_EXIT status=$CHAIN_JOB_STATUS clips=$c" || true
    echo "$LABEL pass=$PASS exit=${CHAIN_JOB_EXIT:-none}" >> $D/$N.labels
    [ "$CHAIN_JOB_EXIT" = 0 ] && continue
    if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ] || [ "$CHAIN_JOB_EXIT" = 7 ]; then
      [ "$CHAIN_JOB_EXIT" = 7 ] || sleep 120  # a user's job took the box (users go first): the next job waits its turn
      continue  # resumed in pass 2
    fi
    FAIL=1; say "$LABEL ended ${CHAIN_JOB_EXIT:-unsubmitted}: chain stops"; break 2
  done
done
for LABEL in $LABELS; do [ -e $R/out/${SHA:0:12}-$LABEL/done ] || { [ $FAIL != 0 ] || FAIL=7; }; done
say "chain done fail=$FAIL jobs=$(ran_all)"
