#!/bin/bash
# t1049 chain (from t1048's chain1048.sh): the blx04 broker jobs of run1049.sh, one label after another (s025, s020,
# s015), each resubmitted while it ends with exit 7 (out of time, or a user's job took the box) and resumed from its
# clips. A test file's first job converts its weights (run1049.sh).
#   chain1049.sh <commit> [labels] [name]   launched with: ttp detach --idle-ok "waits on the blx04 broker" <name> -- ...
# Before every submit: run1049.sh's input checks on the host (no job may die on a missing input). After every job:
# post1049.py numbers (measures the label's clips with the chat agent's shimmer.py and shimser.py, CPU only, between
# jobs so no clip renders beside it), then the label's rows as a note.
# Disk (coordinator update of 06:23 PST 11-30): once a test label's 4 clips are published and scored, its own
# converted weights (39 G) and its own fused file (40 G), each a literal path under this task's data folder, are
# deleted, before the next label converts; with an unscored label's weights still there the chain stops instead of
# converting a second set. Before every new submit the data folder's size is read: if the step would take it over
# 950 G the chain first frees this task's own space (the other test label's fused file, fused again on its turn with
# the same script, sha256 checked against its row), and if nothing is left it says so in a note and holds the submit.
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
# this task's own fused file of a test label: the one literal path each
own_fuse() {
  case $1 in
    s020) echo /home/smarton/fasth3/data/t1049/w/v1tm020.safetensors ;;
    s015) echo /home/smarton/fasth3/data/t1049/w/v1tm015.safetensors ;;
  esac
}
drop_fuse() {  # <label> <why>: look, check that no link names it, then delete (a regular file of ours, never a link)
  local f l; f=$(own_fuse $1); [ -n "$f" ] || return 0
  [ -f "$f" ] && [ ! -L "$f" ] || return 0
  l=$(find /home/smarton/fasth3/data/t1049 $DEST -type l -lname "*$(basename "$f")" 2>/dev/null | head -3)
  [ -z "$l" ] || { say "$1 fused file kept: a link names it ($l)"; return 1; }
  say "$1 deleting its fused file ($2): $(ls -la "$f" | cut -c1-170); its sha256 and bytes stay in $R/fuse_rows.jsonl"
  case $1 in
    s020) rm -f /home/smarton/fasth3/data/t1049/w/v1tm020.safetensors ;;
    s015) rm -f /home/smarton/fasth3/data/t1049/w/v1tm015.safetensors ;;
  esac
}
fuse_again() {  # <label>: a test file deleted for room is fused again (fuse1049.sh's command); sha256 must equal its row
  local f s stem want got; f=$(own_fuse $1); [ -n "$f" ] || return 0
  [ ! -e "$f" ] || return 0
  case $1 in s020) s=0.20; stem=v1tm020 ;; s015) s=0.15; stem=v1tm015 ;; esac
  want=$(grep "\"name\":\"$stem\"" $R/fuse_rows.jsonl | tail -1 | sed 's/.*"sha256": *"\([0-9a-f]*\)".*/\1/')
  say "$1 fusing $stem again (deleted for disk room; about 7 min of CPU)"
  $P/harness/bin/fasth3-cpu ionice -c3 /home/smarton/sulphur/ltx-server/.venv/bin/python3 -I -B $D/fuse_det.py \
    /home/sulphur/models/v1/v1t.safetensors /home/sulphur/models/mystic-h3/MysticXXX_MMH3-V5.safetensors $s "$f" \
    > $R/tmp/$stem.again.row 2>> $D/$N.log || return 1
  got=$(sed -n 's/.*"sha256": *"\([0-9a-f]*\)".*/\1/p' $R/tmp/$stem.again.row | tail -1)
  [ -n "$want" ] && [ "$got" = "$want" ] || { say "$1 fused again, but its sha256 ${got:-none} is not its row's ${want:-none}"; return 1; }
}
data_g() { timeout 120 du -sxBG /home/smarton/fasth3/data 2>/dev/null | cut -f1 | tr -d G; }
room() {  # <label>: before a new submit. What the label still adds: its converted weights (40 G until whole) and its
          # fused file when that was deleted for room (40 G). Over 950 G: free our own space, else say so and hold.
  local g add=0 c f have n=0 said=0 o
  c=$(own_cache $1); f=$(own_fuse $1)
  if [ -n "$c" ]; then
    have=0; [ ! -d "$c" ] || have=$(timeout 120 du -sxBG "$c" 2>/dev/null | cut -f1 | tr -d G)
    add=$((40 - ${have:-0})); [ $add -ge 0 ] || add=0
    [ -e "$f" ] || add=$((add + 40))
  fi
  while :; do
    g=$(data_g)
    [ -n "$g" ] || { say "$1 data folder size not read (the scan timed out): submitting, the submit gate reads it again"; return 0; }
    if [ $((g + add)) -le 950 ]; then echo "[chain] $(now) $1: data folder $g G + $add G for this step, at or under 950 G" >> $D/$N.log; return 0; fi
    for o in s020 s015; do  # our own space: another test label's fused file (fused again on its turn)
      [ $o != $1 ] || continue
      [ -f "$(own_fuse $o)" ] || continue
      if drop_fuse $o "room for $1: the data folder is $g G and this step adds $add G, over 950 G"; then continue 2; fi
    done
    if [ $said = 0 ]; then
      said=1; say "$1 submit held: data folder $g G + $add G for this step is over 950 G and nothing of ours is left to free"
      ttp note "update: t1049 holds its next blx04 submit ($1): /home/smarton/fasth3/data is $g G and this step adds $add G, over the 950 G line, and nothing of this task's own is left to free (own folder: $(timeout 60 du -sxBG $R 2>/dev/null | cut -f1)). The chain reads the size again every 5 min for 2 h and submits once it fits; nothing is submitted into a refusal." >> $D/$N.log 2>&1 || true
    fi
    n=$((n + 1)); [ $n -le 24 ] || return 1
    sleep 300
  done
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
  if [ -e $O/done ] && [ "$(grep -c "\"row\": \"$LABEL\"" $DEST/shimmer.jsonl 2>/dev/null || true)" = 4 ] \
     && [ "$(ls $DEST/clips/$LABEL-c*.mp4 2>/dev/null | wc -l)" = 4 ]; then  # a relaunch after this label ended
    say "$LABEL already rendered, published and scored: no job"
    grep -q "^$LABEL " $D/$N.labels 2>/dev/null || echo "$LABEL exit=0 scored=1" >> $D/$N.labels
    drop_cache $LABEL; drop_fuse $LABEL "its 4 clips are published and scored" || true
    continue
  fi
  for other in s020 s015; do  # one set of own converted weights at a time
    [ $other = $LABEL ] || [ -z "$(own_cache $LABEL)" ] || [ ! -d "$(own_cache $other)" ] || {
      say "$LABEL not started: the converted weights of $other are still on disk (its clips are not scored)"; FAIL=14; exit 0; }
  done
  ran=0; t=0; CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=
  while [ $ran -lt 4 ] && [ $t -lt 40 ]; do
    t=$((t + 1))
    if ! grep -q "^$LABEL.$t"$'\t' "$CHAIN_STATE" 2>/dev/null; then  # a new submit, not a job to adopt
      room $LABEL || { say "$LABEL.$t not submitted: no room under 950 G in the data folder after 2 h"; FAIL=15; exit 0; }
      fuse_again $LABEL || { say "$LABEL.$t not submitted: its fused file is missing and the new fuse failed (see $N.log)"; FAIL=13; exit 0; }
    fi
    bash $D/run1049.sh "$SHA" $LABEL check >> $D/$N.log 2>&1 || { say "$LABEL.$t input check failed (nothing submitted): $(tail -2 $D/$N.log | head -1)"; FAIL=13; exit 0; }
    grep -q "^$LABEL.$t"$'\t' "$CHAIN_STATE" 2>/dev/null || \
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
  if [ "$CHAIN_JOB_EXIT" = 0 ] && [ -e $O/done ] && [ $scored = 1 ] && [ "$(ls $DEST/clips/$LABEL-c*.mp4 2>/dev/null | wc -l)" = 4 ]; then
    drop_cache $LABEL; drop_fuse $LABEL "its 4 clips are published and scored" || true
  fi
  echo "$LABEL exit=${CHAIN_JOB_EXIT:-none} scored=$scored" >> $D/$N.labels  # a label's line here ends the wait on it
  # a hard failure of one label does not hold the next: each is its own evidence (a device fault stops all, above)
done
say "chain done fail=$FAIL"
