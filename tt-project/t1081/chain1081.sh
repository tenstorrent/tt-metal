#!/bin/bash
# t1081 chain (from t1081's chain1081.sh): the blx04 broker jobs of run1081.sh, one label after another, at most
# <max jobs> jobs that ran in all (plan: 4 jobs; the cap leaves room for a resume). A label that ends with exit 7
# (out of time, or a user's job took the box) is resumed from its clips in a second pass, after every label has run.
#   chain1081.sh <commit> [labels] [name] [max jobs]
#   launched with: ttp detach <name> --idle-ok "waits on the blx04 broker" -- ...
# Before every submit: run1081.sh's input checks on the host (no job may die on a missing input). After every job:
# one line in <name>.results, a progress note with the speed lines of note1081.py (speed only; the quality measures
# run after the chain, not beside a timed clip), then export1081.py through fasth3-cpu: the job's raw frames become
# crc-checked lossless copies and are freed, before the next submit, so no CPU work of ours runs beside a timed job.
# A label that fails (not exit 0 or 7) ends the chain, except lofi (a decode path never run on this tree): the chain
# goes on to the next label and ends with fail=1. Once no timed decode is left to run (o10, o4 done, lofi done or
# failed), `hook1081.sh timed-done` starts beside the rest (the scoring, if the hook is there by then); at the end
# the chain waits for it and runs `hook1081.sh all-done`.
# Results: <name>.results (one line a job, PST); <name>.done holds the exit code when the chain ends.
# Message id 2074 (00:06 PST 12-01): no 8-forward job. The reference clips of lofi (4 s) and d10 (10 s) are 4 forwards
# all dense, and every job from then on runs with prompt reuse off (run1081.sh). The first chain ended at lofi's
# input check (the label was switched off before any submit); a relaunch writes a `relaunch` line in <name>.results
# and skips the labels that are done.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1081; P=/home/smarton/fasth3/tt-metal/tt-project
SHA=${1:?commit}; LABELS=${2:-o10 o4 lofi d10}; N=${3:-chain1081}; MAXJOBS=${4:-6}
export FH_URGENT_TASK=t1081
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
[ ! -s $D/$N.results ] || echo "relaunch $(TZ=America/Los_Angeles date '+%H:%M PST'): labels $LABELS (done ones are skipped)" >> $D/$N.results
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
declare -A TRY FAILED
HOOK=; HOOKPID=
timed_done() {
  local l
  for l in $LABELS; do
    [ $l = d10 ] || [ -e $R/out/${SHA:0:12}-$l/done ] || { [ $l = lofi ] && [ -n "${FAILED[lofi]:-}" ]; } || return 1
  done
}
hook() { [ ! -r $D/hook1081.sh ] || bash $D/hook1081.sh $1 "$SHA" >> $D/$N.hook.log 2>&1 || echo "hook $1 rc=$?" >> $D/$N.hook.log; }
start_hook() { [ -n "$HOOK" ] || ! timed_done || { HOOK=1; hook timed-done & HOOKPID=$!; say "timed labels ended: hook timed-done started"; }; }
for PASS in 1 2; do
  for LABEL in $LABELS; do
    O=$R/out/${SHA:0:12}-$LABEL
    [ ! -e $O/done ] || continue
    [ -z "${FAILED[$LABEL]:-}" ] || continue
    [ "$(ran_all)" -lt "$MAXJOBS" ] || { say "job cap $MAXJOBS reached before $LABEL (pass $PASS)"; FAIL=2; break 2; }
    spec=$D/spec-$LABEL.txt
    printf 'ID=t1081-%s\nTASK=t1081\nCONFIG=t1081-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1081.sh %s %s\n' \
      $LABEL $LABEL $R $P/t636/env636.yaml $D "$SHA" $LABEL > $spec
    CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0
    while [ ${TRY[$LABEL]:-0} -lt 30 ]; do  # one job that starts; a cancel or an expiry in the queue is no try
      TRY[$LABEL]=$((${TRY[$LABEL]:-0} + 1)); t=${TRY[$LABEL]}
      bash $D/run1081.sh "$SHA" $LABEL check >> $D/$N.log 2>&1 || { say "$LABEL.$t input check failed (nothing submitted): $(tail -2 $D/$N.log | head -1)"; FAIL=13; exit 0; }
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
      ttp progress report failure --key t1081-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
      FAIL=99; exit 0
    fi
    c=$(clips $O)
    say "$LABEL.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc clips=$c box=blx04"
    T=$(timeout 120 python3 -I $D/note1081.py $O 2>> $D/$N.log) || T="(no speed lines: note1081.py failed, see $D/$N.log)"
    case $LABEL in
      lofi) A="decodes of task 1066's saved stream latents (3 dense + 1 Sol sparse forwards), then the 4 s background references at 4 forwards all dense, prompt reuse off" ;;
      d10) A="the 10 s background references at 4 forwards all dense, prompt reuse off; no clip of it is timed for the table" ;;
      *) A="3 dense + 1 Sol sparse forwards, prompt reuse on" ;;
    esac
    ttp note "t1081 VAE cuts, blx04 job $CHAIN_JOB_ID (label $LABEL, ltx-rt ${SHA:0:12}, Mystic 0.25, 1344x768, $A) ended $(now), exit $CHAIN_JOB_EXIT, $c clips in $O. Speed only, the verdict follows the quality measures. $T" >> $D/$N.log 2>&1 || true
    ttp obligation progress o350 "t1081: blx04 job $CHAIN_JOB_ID (label $LABEL) ended $(now), exit $CHAIN_JOB_EXIT, $c clips in $O; one line a job in $D/$N.results" >> $D/$N.log 2>&1 || true
    k=failure; { [ "$CHAIN_JOB_EXIT" = 0 ] || [ "$CHAIN_JOB_EXIT" = 7 ]; } && k=result
    ttp progress report $k --key t1081-$LABEL "blx04 job $CHAIN_JOB_ID ($LABEL, VAE cuts at ${SHA:0:12}): exit=$CHAIN_JOB_EXIT status=$CHAIN_JOB_STATUS clips=$c" || true
    x=0; $P/harness/bin/fasth3-cpu python3 -I $D/export1081.py $O $R/exports >> $D/$N.log 2>&1 || x=$?
    say "$LABEL.$t lossless copies rc=$x: $(tail -1 $D/$N.log)"
    [ $x = 0 ] || { FAIL=14; say "$LABEL: a lossless copy did not match its raw frames (raw kept): chain stops"; break 2; }
    echo "$LABEL pass=$PASS exit=${CHAIN_JOB_EXIT:-none}" >> $D/$N.labels
    start_hook
    [ "$CHAIN_JOB_EXIT" = 0 ] && continue
    if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ] || [ "$CHAIN_JOB_EXIT" = 7 ]; then
      [ "$CHAIN_JOB_EXIT" = 7 ] || sleep 120  # a user's job took the box (users go first): the next job waits its turn
      continue  # resumed in pass 2
    fi
    FAIL=1; FAILED[$LABEL]=1
    if [ $LABEL = lofi ]; then say "lofi ended ${CHAIN_JOB_EXIT:-unsubmitted}: not resumed, the chain goes on"; start_hook; continue; fi
    say "$LABEL ended ${CHAIN_JOB_EXIT:-unsubmitted}: chain stops"; break 2
  done
done
for LABEL in $LABELS; do [ -e $R/out/${SHA:0:12}-$LABEL/done ] || { [ $FAIL != 0 ] || FAIL=7; }; done
[ -n "$HOOK" ] || { HOOK=1; say "no timed job left: hook timed-done"; hook timed-done; }
[ -z "$HOOKPID" ] || wait $HOOKPID || true
hook all-done
say "chain done fail=$FAIL jobs=$(ran_all)"
