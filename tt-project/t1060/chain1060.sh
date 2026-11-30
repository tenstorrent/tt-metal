#!/bin/bash
# t1060 chain (bug hunt row 2, order o278): HyperFlow, then LightX2V v1.3, from the tt-metal main build. Per model
# the blx04 broker jobs of run1060.sh, one after another: weights jobs while main's own weight cache is cold (each
# ends with exit 7 and the next goes on from the tensors on disk), then the render job or jobs, resumed clip by clip.
# After a model's clips: post1060.py on the CPU in the background (exports from the same frames, PSNR against the
# ltx-rt row, the two fine-noise measures, sheets, ROW2.txt and the page) with a result note per cell, and
# HyperFlow's converted transformer is deleted before LightX2V's is written (63 G each).
#   chain1060.sh <commit> [name]   launched with: ttp detach <name> --idle-ok "waits on the blx04 broker" -- ...
# Results: <name>.results (PST); <name>.<label>.posted once that model's rows are out; <name>.done = exit code.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1060; P=/home/smarton/fasth3/tt-metal/tt-project
SHA=${1:?commit}; N=${2:-chain1060}
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
export FH_URGENT_TASK=t1060
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=2
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; wait; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
clips() { ls $1/*.mp4 2>/dev/null | grep -vc tmp || true; }
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
running_id() { tt-device-mcp status 2>/dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } r && $1 ~ /^[0-9]+$/ { print $1; exit }'; }
# the CPU rows of one model, in the background: only with the checked script (post1060.ready), a note per cell
post() {
  local L=$1 n=0 line
  until [ -e $D/post1060.ready ]; do
    n=$((n + 1)); [ $n -le 240 ] || { say "post1060.ready still missing after 2 h: $L clips on disk, nothing scored"; return 0; }
    sleep 30; done
  $P/harness/bin/fasth3-cpu $PY -I $D/post1060.py $L >> $D/$N.post-$L.log 2>&1 || say "post $L ended $? (see $N.post-$L.log)"
  grep -a '^NOTE: ' $D/$N.post-$L.log | sed 's/^NOTE: //' | while IFS= read -r line; do ttp note "$line" >> $D/$N.log 2>&1 || true; done
  say "post $L: $(grep -ac '^NOTE: ' $D/$N.post-$L.log || true) notes"
  ttp obligation progress o278 "t1060 row 2 (tt-metal main ${SHA:0:12}): $L rows written $(now): $(grep -a '^NOTE: ' $D/$N.post-$L.log | head -2 | cut -c7-500 | tr '\n' ' ') Folder: /home/smarton/fasth3/private/fine-noise/row2-main" >> $D/$N.log 2>&1 || true
  echo "$(now)" > $D/$N.$L.posted
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; FAIL=11; exit 0; }
  sleep 120; done
for LABEL in hf lx; do
  spec=$D/spec-$LABEL.txt; O=$R/out/${SHA:0:12}-$LABEL
  if [ -e $O/done ] && [ "$(clips $O)" = 2 ]; then say "$LABEL: both clips already on disk"; post $LABEL & continue; fi
  if [ $LABEL = lx ]; then  # HyperFlow's clips are kept: its converted transformer goes before LightX2V's is written
    for leaf in $R/dit_cache/minimax-h3/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_*; do
      [ -d "$leaf" ] || continue
      case $leaf in $R/dit_cache/minimax-h3/transformer_*) rm -rf -- "$leaf"; say "deleted $(basename $leaf)" ;; esac
    done
  fi
  ran=0; t=0; CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=
  while [ $ran -lt 10 ] && [ $t -lt 40 ]; do
    t=$((t + 1))
    bash $D/run1060.sh "$SHA" $LABEL check >> $D/$N.log 2>&1 || { say "$LABEL.$t input check failed (nothing submitted): $(tail -2 $D/$N.log | head -1)"; FAIL=13; break; }
    grep -q "^$LABEL.$t	" "$CHAIN_STATE" 2>/dev/null || \
      ttp obligation progress o278 "t1060 row 2 (tt-metal main ${SHA:0:12}): submitting blx04 job $LABEL.$t ($(clips $O) of 2 clips on disk; weights $([ -e $O/weights.ready ] && echo ready || echo converting)) $(now); rule written first: $D/RULE.txt" >> $D/$N.log 2>&1 || true
    rc=0; chain_job $LABEL.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
    L=; [ -z "$CHAIN_JOB_ID" ] || L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
    if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
      hold=$(running_id); n=0
      say "$LABEL.$t job=$CHAIN_JOB_ID cancelled in the queue (no try); waits for job ${hold:-none} to end"
      while [ -n "$hold" ] && [ "$(running_id)" = "$hold" ] && [ $n -lt 90 ]; do n=$((n + 1)); sleep 60; done
      continue
    fi
    if [ "$CHAIN_JOB_STATUS" = expired ]; then say "$LABEL.$t job=$CHAIN_JOB_ID expired in the queue with a host reboot (no try)"; continue; fi
    [ -n "$CHAIN_JOB_ID" ] || { say "$LABEL.$t no job (rc=$rc)"; FAIL=12; break; }
    ran=$((ran + 1))
    if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t1060-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
      FAIL=99; exit 0
    fi
    prep=$(tail -1 $O/prep.jsonl 2>/dev/null | cut -c1-300)
    say "$LABEL.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc clips=$(clips $O) ready=$([ -e $O/weights.ready ] && echo yes || echo no) stopped=$(cat $O/stopped 2>/dev/null | cut -c1-80) prep=$prep box=blx04"
    echo "$(now) $LABEL.$t $CHAIN_JOB_ID $CHAIN_JOB_EXIT" > $D/$N.first
    if [ "$CHAIN_JOB_EXIT" = 0 ] || [ "$CHAIN_JOB_EXIT" = 7 ]; then
      ttp progress report result --key t1060-$LABEL-$t "blx04 job $CHAIN_JOB_ID ($LABEL from main ${SHA:0:12}): exit=$CHAIN_JOB_EXIT clips=$(clips $O) of 2 weights=$([ -e $O/weights.ready ] && echo ready || echo converting)" >> $D/$N.log 2>&1 || true
    fi
    [ "$CHAIN_JOB_EXIT" = 0 ] && break
    [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ] || [ "$CHAIN_JOB_EXIT" = 7 ] || break
    [ "$CHAIN_JOB_EXIT" = 7 ] || sleep 120  # a user's job took the box (users go first): the next try waits its turn and resumes
  done
  if [ "$CHAIN_JOB_EXIT" != 0 ]; then
    [ $FAIL != 0 ] || FAIL=1; say "$LABEL ended ${CHAIN_JOB_EXIT:-unsubmitted} after $ran jobs"
    ttp progress report failure --key t1060-$LABEL "blx04 job ${CHAIN_JOB_ID:-none} ($LABEL from main ${SHA:0:12}): exit=${CHAIN_JOB_EXIT:-unsubmitted} status=$CHAIN_JOB_STATUS after $ran jobs" >> $D/$N.log 2>&1 || true
    ttp note "result: $([ $LABEL = hf ] && echo hyperflow || echo lightx2v)-main: no clips yet: blx04 job ${CHAIN_JOB_ID:-none} ended ${CHAIN_JOB_EXIT:-unsubmitted} ($CHAIN_JOB_STATUS) after $ran jobs $(now), $(clips $O) of 2 clips on disk. Log: $O/batch/run.last.log" >> $D/$N.log 2>&1 || true
    exit 0  # the same code renders the other model: the task looks at the failure first
  fi
  say "$LABEL: both clips on disk after $ran jobs"
  post $LABEL &
done
wait
say "chain done fail=$FAIL"
