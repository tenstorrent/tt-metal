#!/bin/bash
# t1048 chain for the QKV confirm (CONFIRM-RULE.txt; the coordinator's update of 11:25 PST 11-30): QKV hifi4 alone
# against the served-math control from the same noise, in two cells: Turbo 8 forwards Sol (12 clips, then the same 12
# at 6 forwards while the job has room) and Mystic 0.25 8 forwards dense (16 clips). One model load a job, so 4 broker
# jobs (600 s, preemptable, never 1200): Turbo control, Turbo QKV, Mystic control, Mystic QKV. A job that started
# counts: no fifth job, no rerun. Scored by confirm1048.py.
#   chain1048q.sh <commit> [name]   launched with: ttp detach <name> --idle-ok "waits on the blx04 broker" -- ...
# The scoring starts only once confirm1048.ready exists. Results: <name>.results (PST); <name>.scored once the result
# note is out; <name>.done holds the exit code at the end.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1048; P=/home/smarton/fasth3/tt-metal/tt-project
DEST=/home/smarton/fasth3/private/dense-parity-v1t/slow-camera-switches/qkv-confirm
SHA=${1:?commit}; N=${2:-chain1048q}; S=${SHA:0:12}
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
export FH_URGENT_TASK=t1048
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "${D:?}/${N:?}.done" "${D:?}/${N:?}.scored"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=4
FAIL=0; JOBS=0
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
clips() { ls $R/out/$S-turbo-cq_*/*.mp4 $R/out/$S-mystic-cq_*/*.mp4 2>/dev/null | grep -vc tmp || true; }
main_clips() { ls $R/out/$S-$1/*-sol-c*.mp4 $R/out/$S-$1/*-dense-c*.mp4 2>/dev/null | grep -vc tmp || true; }  # the cell's 8-forward clips of a label
IDS=
job() {  # job <label> <the cell's clip count>: one broker job that started; one cancelled in the queue or expired never started and is submitted again
  local label=$1 want=$2 t=0 rc L hold n ev
  while [ $t -lt 30 ]; do
    t=$((t + 1))
    bash $D/run1048.sh "$SHA" $label check >> $D/$N.log 2>&1 || { say "$label.$t input check failed (nothing submitted): $(tail -2 $D/$N.log | head -1)"; FAIL=13; return 1; }
    rc=0; chain_job $label.$t $D/blx04-submit.sh $D/spec-$label.txt < /dev/null || rc=$?
    L=; [ -z "$CHAIN_JOB_ID" ] || L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
    if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
      hold=$(running_id); n=0
      say "$label.$t job=$CHAIN_JOB_ID cancelled in the queue (no try); waits for job ${hold:-none} to end"
      while [ -n "$hold" ] && [ "$(running_id)" = "$hold" ] && [ $n -lt 90 ]; do n=$((n + 1)); sleep 60; done
      continue
    fi
    if [ "$CHAIN_JOB_STATUS" = expired ]; then say "$label.$t job=$CHAIN_JOB_ID expired in the queue with a host reboot (no try)"; continue; fi
    [ -n "$CHAIN_JOB_ID" ] || { say "$label.$t no job (chain_job rc=$rc): nothing ran"; FAIL=12; return 1; }
    JOBS=$((JOBS + 1)); IDS="$IDS $CHAIN_JOB_ID"
    if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t1048-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
      FAIL=99; return 1
    fi
    say "$label job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc cell_clips=$(main_clips $label) of $want all_clips=$(clips) jobs_ran=$JOBS of 4 box=blx04"
    [ "$CHAIN_JOB_EXIT" = 0 ] && return 0
    [ "$CHAIN_JOB_EXIT" = 7 ] && return 0  # out of time by its own budget: the clips on disk are what the cell has
    if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; then sleep 120; return 0; fi  # a user's job took the box (users go first)
    [ "$(main_clips $label)" -ge $want ] && return 0  # the cell's clips are complete: only the add-on or the exit failed
    FAIL=1; return 1  # a real failure with the cell short: the other jobs are not spent on the same fault
  done
  return 0
}
ttp obligation progress o278 "t1048 QKV confirm (QKV hifi4 alone against the served-math control, Turbo 8 forwards Sol and Mystic 0.25 8 forwards dense, 12 and 16 clips): submitting the first of 4 blx04 jobs $(now); rule written first: $D/CONFIRM-RULE.txt" >> $D/$N.log 2>&1 || true
job turbo-cq_base 12 && job turbo-cq_qkv 12 && job mystic-cq_base 16 && job mystic-cq_qkv 16 || true
[ $FAIL != 99 ] || exit 0
k=failure; [ $FAIL != 0 ] || k=result
ttp progress report $k --key t1048-confirm "QKV confirm at $S: blx04 jobs$IDS, $(clips) of 80 clips on disk (cells: Turbo $(main_clips turbo-cq_base)+$(main_clips turbo-cq_qkv) of 12+12, Mystic $(main_clips mystic-cq_base)+$(main_clips mystic-cq_qkv) of 16+16), fail=$FAIL last exit=$CHAIN_JOB_EXIT status=$CHAIN_JOB_STATUS" || true
if [ "$(main_clips turbo-cq_qkv)" = 0 ] && [ "$(main_clips mystic-cq_qkv)" = 0 ]; then say "no arm clip on disk after $JOBS jobs (fail=$FAIL): nothing to score"; exit 0; fi
n=0; until [ -e $D/confirm1048.ready ]; do
  n=$((n + 1)); [ $n -le 120 ] || { say "confirm1048.ready still missing after 60 min: clips on disk, nothing scored"; FAIL=14; exit 0; }
  sleep 30; done
score() { $P/harness/bin/fasth3-cpu $PY -I $D/confirm1048.py $1 2>> $D/$N.log | tee -a $D/$N.log | sed -n 's/^ROWS: //p' | tail -1; }
rows=$(score score) || true
say "score: ${rows:-none (failed: see $N.log)}"
$P/harness/bin/fasth3-cpu $PY -I $D/confirm1048.py pairs >> $D/$N.log 2>&1 || say "pairs failed (see $N.log)"
ttp note "result: QKV confirm (MINIMAX_H3_QKV_MM_FIDELITY=hifi4 alone against the served-math control from the same noise; blx04 jobs$IDS, scored $(now)): ${rows:-no rows (see $D/$N.log)} Folder: $DEST (CONFIRM.txt, index.html with every clip alone and side by side, control left, arm right; rule RULE.txt, written before the first job). Background and VBench rows follow. No default changes: a proposal." >> $D/$N.log 2>&1 || true
echo "$(now)" > $D/$N.scored
ttp obligation progress o278 "t1048 QKV confirm scored $(now) (blx04 jobs$IDS): ${rows:0:700} Folder: $DEST" >> $D/$N.log 2>&1 || true
# after the note: the background rows, VBench, the page with both
$P/harness/bin/fasth3-cpu $PY $P/t990/bgstab.py --pairs $DEST/bg-pairs.txt --out $DEST/bg-rows.jsonl >> $D/$N.bg.log 2>&1 || say "bgstab ended $? (see $N.bg.log)"
rows=$(score page) || true
say "with the background rows: ${rows:-none (failed: see $N.log)}"
if [ -s $DEST/vbench.list ]; then
  $P/harness/bin/fasth3-score --list $DEST/vbench.list >> $D/$N.vb.log 2>&1 || say "VBench ended $? (see $N.vb.log)"
  rows=$(score page) || true
  say "with VBench: ${rows:-none (failed: see $N.log)}"
fi
say "chain done fail=$FAIL jobs_ran=$JOBS ids=$IDS"
