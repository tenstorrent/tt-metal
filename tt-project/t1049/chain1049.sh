#!/bin/bash
# t1049 chain (from t1048's chain1048.sh): the blx04 broker jobs of run1049.sh, one label after another (s025, s020,
# s015), each resubmitted while it ends with exit 7 (out of time, or a user's job took the box) and resumed from its
# clips. A test file's first job converts its weights (run1049.sh).
#   chain1049.sh <commit> [labels] [name]   launched with: ttp detach --idle-ok "waits on the blx04 broker" <name> -- ...
# Before every submit: run1049.sh's input checks on the host (no job may die on a missing input). After every job:
# post1049.py numbers (measures the label's clips with the chat agent's shimmer.py and shimser.py, CPU only, between
# jobs so no clip renders beside it), then the label's rows as a note.
# Disk: once a test label's 4 clips are on disk and scored, its own converted weights (39 G, a literal path under
# this task's data folder) are deleted, before the next label converts; with an unscored label's weights still there
# the chain stops instead of converting a second set.
# Results: <name>.results (one line a job, PST); <name>.done holds the exit code when the chain ends.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1049; P=/home/smarton/fasth3/tt-metal/tt-project
DEST=/home/smarton/fasth3/private/dense-parity-v1t/mystic-build
SHA=${1:?commit}; N=${3:-chain1049}
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
export FH_URGENT_TASK=t1049
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=5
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
# this task's own converted weights of a test label: the one literal folder each
own_cache() {
  case $1 in
    s020) echo /home/smarton/fasth3/data/t1049/dit_cache/minimax-h3/comfy_pruned_v1tm020_40222982784_resident_adaln ;;
    s015) echo /home/smarton/fasth3/data/t1049/dit_cache/minimax-h3/comfy_pruned_v1tm015_40222982784_resident_adaln ;;
  esac
}
drop_cache() {  # <label>: look, then delete (a real folder of ours, never a link)
  local c; c=$(own_cache $1); [ -n "$c" ] || return 0
  [ -d "$c" ] && [ ! -L "$c" ] || return 0
  say "$1 deleting its converted weights: $c ($(timeout 120 du -sxh "$c" 2>/dev/null | cut -f1), $(find "$c" -maxdepth 2 | wc -l) entries)"
  ls -la "$c" >> $D/$N.log 2>&1
  rm -rf "$c"
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; FAIL=11; exit 0; }
  sleep 120; done
running_id() { tt-device-mcp status 2>/dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } r && $1 ~ /^[0-9]+$/ { print $1; exit }'; }
for LABEL in ${2:-s025 s020 s015}; do
  spec=$D/spec-$LABEL.txt
  printf 'ID=t1049-%s\nTASK=t1049\nCONFIG=t1049-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1049.sh %s %s\n' \
    $LABEL $LABEL $R $P/t636/env636.yaml $D "$SHA" $LABEL > $spec
  O=$R/out/${SHA:0:12}-$LABEL
  for other in s020 s015; do  # one set of own converted weights at a time
    [ $other = $LABEL ] || [ -z "$(own_cache $LABEL)" ] || [ ! -d "$(own_cache $other)" ] || {
      say "$LABEL not started: the converted weights of $other are still on disk (its clips are not scored)"; FAIL=14; exit 0; }
  done
  ran=0; t=0; CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=
  while [ $ran -lt 4 ] && [ $t -lt 40 ]; do
    t=$((t + 1))
    bash $D/run1049.sh "$SHA" $LABEL check >> $D/$N.log 2>&1 || { say "$LABEL.$t input check failed (nothing submitted): $(tail -2 $D/$N.log | head -1)"; FAIL=13; exit 0; }
    grep -q "^$LABEL.$t	" "$CHAIN_STATE" 2>/dev/null || \
      ttp obligation progress o278 "t1049 Mystic strength rows: submitting blx04 job $LABEL.$t ($(ls $O/*.mp4 2>/dev/null | grep -vc tmp || true) of 4 $LABEL clips on disk) $(now); rows: $D/$N.results" >> $D/$N.log 2>&1 || true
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
      ttp progress report failure --key t1049-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
      FAIL=99; exit 0
    fi
    say "$LABEL.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc clips=$(ls $O/*.mp4 2>/dev/null | grep -vc tmp || true) box=blx04 $(grep -a '^\[t1049\] rc=' $O/batch/run.log 2>/dev/null | tail -1 | cut -c1-200)"
    [ "$CHAIN_JOB_EXIT" = 0 ] && break
    [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ] || [ "$CHAIN_JOB_EXIT" = 7 ] || break
    [ "$CHAIN_JOB_EXIT" = 7 ] || sleep 120  # a user's job took the box (users go first): the next try waits its turn and resumes
  done
  # the label's rows: measure its clips (CPU, one process, at most 4 threads), then the note with PST time
  rows=; scored=0
  if [ -e $D/post1049.py ]; then
    rows=$($P/harness/bin/fasth3-cpu $PY -I $D/post1049.py numbers $LABEL 2>> $D/$N.log | tee -a $D/$N.log | sed -n 's/^ROWS: //p' | tail -1) || true
    [ -z "$rows" ] || [ "$(grep -c "\"row\": \"$LABEL\"" $DEST/shimmer.jsonl 2>/dev/null || true)" != 4 ] || scored=1
  fi
  say "$LABEL rows: ${rows:-none (not scored: see $N.log)}"
  ttp note "result (first look, the table and the reading follow): Mystic strength row $LABEL at 1344x768, export: /v1 path, x264 ultrafast crf 20, no sharpen; blx04 job $CHAIN_JOB_ID ended $(now) (exit $CHAIN_JOB_EXIT): ${rows:-no rows yet (see $D/$N.log)} Rule: $DEST/RULES.txt" >> $D/$N.log 2>&1 || true
  k=failure; [ "$CHAIN_JOB_EXIT" = 0 ] && k=result
  ttp progress report $k --key t1049-$LABEL "blx04 job $CHAIN_JOB_ID ($LABEL, Mystic strength rows at ${SHA:0:12}): exit=$CHAIN_JOB_EXIT status=$CHAIN_JOB_STATUS scored=$scored" || true
  [ "$CHAIN_JOB_EXIT" = 0 ] || { FAIL=1; say "$LABEL ended ${CHAIN_JOB_EXIT:-unsubmitted} after $ran jobs"; }
  if [ "$CHAIN_JOB_EXIT" = 0 ] && [ -e $O/done ] && [ $scored = 1 ]; then drop_cache $LABEL; fi
  echo "$LABEL exit=${CHAIN_JOB_EXIT:-none} scored=$scored" >> $D/$N.labels  # a label's line here ends the wait on it
  # a hard failure of one label does not hold the next: each is its own evidence (a device fault stops all, above)
done
say "chain done fail=$FAIL"
