#!/bin/bash
# t1048 chain for the Turbo 6 forwards pair (Sol against dense; message id 1905): the blx04 broker job of
# run1048.sh turbo6-served (8 clips, one model load), resubmitted while it ends with exit 7 (out of time, or a user's
# job took the box) and resumed from its clips; then t6_1048.py on the CPU (rows and seconds by TURBO6-RULE.txt,
# side-by-sides, page), the result note, and after it the web-way rows, the background rows and VBench.
#   chain1048t6.sh <commit> [name]   launched with: ttp detach <name> --idle-ok "waits on the blx04 broker" -- ...
# The scoring starts only once t6_1048.ready exists (t6_1048.py is checked on other clips while the job waits).
# Results: <name>.results (PST); <name>.scored once the result note is out; <name>.done holds the exit code at the end.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1048; P=/home/smarton/fasth3/tt-metal/tt-project
DEST=/home/smarton/fasth3/private/dense-parity-v1t/slow-camera-switches/turbo6-sol
SHA=${1:?commit}; N=${2:-chain1048t6}; LABEL=turbo6-served
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
export FH_URGENT_TASK=t1048
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M" "$D/$N.scored"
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
spec=$D/spec-$LABEL.txt
O=$R/out/${SHA:0:12}-$LABEL
ran=0; t=0; CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=
while [ $ran -lt 5 ] && [ $t -lt 40 ]; do
  t=$((t + 1))
  bash $D/run1048.sh "$SHA" $LABEL check >> $D/$N.log 2>&1 || { say "$LABEL.$t input check failed (nothing submitted): $(tail -2 $D/$N.log | head -1)"; FAIL=13; exit 0; }
  grep -q "^$LABEL.$t	" "$CHAIN_STATE" 2>/dev/null || \
    ttp obligation progress o278 "t1048 Turbo 6 forwards Sol against dense: submitting blx04 job $LABEL.$t ($(ls $O/*.mp4 2>/dev/null | grep -vc tmp || true) of 8 clips on disk) $(now); rule written first: $D/TURBO6-RULE.txt" >> $D/$N.log 2>&1 || true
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
  [ "$CHAIN_JOB_EXIT" = 0 ] && break
  [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ] || [ "$CHAIN_JOB_EXIT" = 7 ] || break
  [ "$CHAIN_JOB_EXIT" = 7 ] || sleep 120  # a user's job took the box (users go first): the next try waits its turn and resumes
done
k=failure; [ "$CHAIN_JOB_EXIT" = 0 ] && k=result
ttp progress report $k --key t1048-$LABEL "blx04 job $CHAIN_JOB_ID ($LABEL, Turbo 6 forwards Sol against dense at ${SHA:0:12}): exit=$CHAIN_JOB_EXIT status=$CHAIN_JOB_STATUS" || true
if [ "$CHAIN_JOB_EXIT" != 0 ]; then
  FAIL=1; say "$LABEL ended ${CHAIN_JOB_EXIT:-unsubmitted} after $ran jobs"
  ttp note "result: Turbo 6 forwards Sol against dense: blx04 job ${CHAIN_JOB_ID:-none} ended ${CHAIN_JOB_EXIT:-unsubmitted} ($CHAIN_JOB_STATUS) after $ran jobs $(now), $(ls $O/*.mp4 2>/dev/null | grep -vc tmp || true) of 8 clips on disk; no rows yet. Log: $D/$N.log" || true
  exit 0
fi
# the rows: only with the checked script (never a half-written one)
n=0; until [ -e $D/t6_1048.ready ]; do
  n=$((n + 1)); [ $n -le 120 ] || { say "t6_1048.ready still missing after 60 min: clips on disk, nothing scored"; FAIL=14; exit 0; }
  sleep 30; done
rows=$($P/harness/bin/fasth3-cpu $PY -I $D/t6_1048.py score 2>> $D/$N.log | tee -a $D/$N.log | sed -n 's/^ROWS: //p' | tail -1) || true
say "score: ${rows:-none (failed: see $N.log)}"
$P/harness/bin/fasth3-cpu $PY -I $D/t6_1048.py pairs >> $D/$N.log 2>&1 || say "pairs failed (see $N.log)"
ttp note "result: Turbo 6 forwards, Sol against dense, slow-camera set (blx04 job $CHAIN_JOB_ID, ended $(now)): ${rows:-no rows (see $D/$N.log)} Folder: $DEST (index.html: each clip and a side-by-side per case and seed, dense left, Sol right; table TURBO6.txt; rule RULE.txt, written before the job). The web-way rows, the background number and VBench follow." || true
echo "$(now)" > $D/$N.scored
ttp obligation progress o278 "t1048 Turbo 6 forwards Sol against dense: scored $(now): ${rows:0:600} Folder: $DEST" >> $D/$N.log 2>&1 || true
# after the note: the web app's encode of the same frames (rows of their own), the background rows, the page, VBench
$P/harness/bin/fasth3-cpu $PY -I $D/t6_1048.py web >> $D/$N.log 2>&1 || say "web rows failed (see $N.log)"
$P/harness/bin/fasth3-cpu $PY $P/t990/bgstab.py --pairs $DEST/bg-pairs.txt --out $DEST/bg-rows.jsonl >> $D/$N.bg.log 2>&1 || say "bgstab ended $? (see $N.bg.log)"
$P/harness/bin/fasth3-cpu $PY -I $D/t6_1048.py page >> $D/$N.log 2>&1 || say "page failed (see $N.log)"
say "rows, pairs, web rows, background done fail=$FAIL; VBench starts"
if [ -s $DEST/vbench.list ]; then
  $P/harness/bin/fasth3-score --list $DEST/vbench.list >> $D/$N.vb.log 2>&1 || say "VBench ended $? (see $N.vb.log)"
  $P/harness/bin/fasth3-cpu $PY -I $D/t6_1048.py page >> $D/$N.log 2>&1 || say "page failed (see $N.log)"
fi
say "chain done fail=$FAIL"
