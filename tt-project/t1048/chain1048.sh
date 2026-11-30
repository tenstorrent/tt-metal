#!/bin/bash
# t1048 chain (from t1039's chain1039.sh): the blx04 broker jobs of run1048.sh, one label after another, each
# resubmitted while it ends with exit 7 (out of time, or a user's job took the box) and resumed from its clips.
#   chain1048.sh <commit> [labels] [name]   launched with: ttp detach <name> --idle-ok "waits on the blx04 broker" -- ...
# Before every submit: run1048.sh's input checks on the host (no job may die on a missing input). After every job:
# post1048.py numbers (copies the job's clips to the deliverable folder and measures them with the chat agent's
# shimmer.py and shimser.py, CPU only, between jobs so no timed clip runs beside it), then the file's rows as a note.
# After the last label: the background-stability rows (tt-project/t990/bgstab.py) and the page again.
# Results: <name>.results (one line a job, PST); <name>.done holds the exit code when the chain ends.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1048; P=/home/smarton/fasth3/tt-metal/tt-project
DEST=/home/smarton/fasth3/private/dense-parity-v1t/slow-camera-switches
SHA=${1:?commit}; N=${3:-chain1048}
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
export FH_URGENT_TASK=t1048
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=7
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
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
for LABEL in ${2:-turbo-served turbo-exact turbo-exactsol mystic-served mystic-exact mystic-exactsol}; do
  FILE=${LABEL%%-*}
  spec=$D/spec-$LABEL.txt
  printf 'ID=t1048-%s\nTASK=t1048\nCONFIG=t1048-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1048.sh %s %s\n' \
    $LABEL $LABEL $R $P/t636/env636.yaml $D "$SHA" $LABEL > $spec
  O=$R/out/${SHA:0:12}-$LABEL
  ran=0; t=0; CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=
  while [ $ran -lt 5 ] && [ $t -lt 40 ]; do
    t=$((t + 1))
    bash $D/run1048.sh "$SHA" $LABEL check >> $D/$N.log 2>&1 || { say "$LABEL.$t input check failed (nothing submitted): $(tail -2 $D/$N.log | head -1)"; FAIL=13; exit 0; }
    grep -q "^$LABEL.$t	" "$CHAIN_STATE" 2>/dev/null || \
      ttp obligation progress o278 "t1048 slow-camera switch table: submitting blx04 job $LABEL.$t ($(ls $O/*.mp4 2>/dev/null | grep -vc tmp || true) $LABEL clips on disk) $(now); rows: $D/$N.results" >> $D/$N.log 2>&1 || true
    rc=0; chain_job $LABEL.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
    L=; [ -z "$CHAIN_JOB_ID" ] || L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
    if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
      hold=$(running_id); n=0
      say "$LABEL.$t job=$CHAIN_JOB_ID cancelled in the queue (no try); waits for job ${hold:-none} to end"
      while [ -n "$hold" ] && [ "$(running_id)" = "$hold" ] && [ $n -lt 90 ]; do n=$((n + 1)); sleep 60; done
      continue
    fi
    if [ "$CHAIN_JOB_STATUS" = expired ]; then say "$LABEL.$t job=$CHAIN_JOB_ID expired in the queue with a host reboot (no try)"; continue; fi
    ran=$((ran + 1))
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t1048-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
      FAIL=99; exit 0
    fi
    say "$LABEL.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc clips=$(ls $O/*.mp4 2>/dev/null | grep -vc tmp || true) box=blx04"
    # the job's rows: copy and measure its clips (CPU, one process, at most 4 threads), then the note with PST time
    rows=$($P/harness/bin/fasth3-cpu $PY -I $D/post1048.py numbers $FILE 2>> $D/$N.log | tee -a $D/$N.log | sed -n 's/^ROWS: //p' | tail -1) || true
    say "$LABEL.$t rows: ${rows:-none (post failed: see $N.log)}"
    ttp note "result: slow-camera switch table, label $LABEL, blx04 job $CHAIN_JOB_ID ended $(now) (exit $CHAIN_JOB_EXIT): ${rows:-no rows (see $D/$N.log)} Table so far: $DEST/SWITCH.txt (rule: $DEST/RULES.txt); the background number and the reading come with the full table." >> $D/$N.log 2>&1 || true
    [ "$CHAIN_JOB_EXIT" = 0 ] && break
    [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ] || [ "$CHAIN_JOB_EXIT" = 7 ] || break
    [ "$CHAIN_JOB_EXIT" = 7 ] || sleep 120  # a user's job took the box (users go first): the next try waits its turn and resumes
  done
  k=failure; [ "$CHAIN_JOB_EXIT" = 0 ] && k=result
  ttp progress report $k --key t1048-$LABEL "blx04 job $CHAIN_JOB_ID ($LABEL, slow-camera switch table at ${SHA:0:12}): exit=$CHAIN_JOB_EXIT status=$CHAIN_JOB_STATUS" || true
  [ "$CHAIN_JOB_EXIT" = 0 ] || { FAIL=1; say "$LABEL ended ${CHAIN_JOB_EXIT:-unsubmitted} after $ran jobs"; }
  echo "$LABEL exit=${CHAIN_JOB_EXIT:-none}" >> $D/$N.labels  # a label's line here ends the wait on it (hand-off probe)
  # a hard failure of one label does not hold the next: each is its own evidence (a device fault stops all, above)
done
# background stability of every arm against the dense base arm's clip (after the shimmer table is posted), then the page
say "device jobs done fail=$FAIL; background rows start"
$P/harness/bin/fasth3-cpu $PY -I $D/post1048.py bgpairs >> $D/$N.log 2>&1 || say "bgpairs failed (see $N.log)"
$P/harness/bin/fasth3-cpu $PY $P/t990/bgstab.py --pairs $DEST/bg-pairs.txt --out $DEST/bg/rows.jsonl >> $D/$N.bg.log 2>&1 || say "bgstab ended $? (see $N.bg.log)"
$P/harness/bin/fasth3-cpu $PY -I $D/post1048.py page >> $D/$N.log 2>&1 || say "page failed (see $N.log)"
say "chain done fail=$FAIL bg_rows=$(wc -l < $DEST/bg/rows.jsonl 2>/dev/null || echo 0)"
