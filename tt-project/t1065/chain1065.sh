#!/bin/bash
# t1065 chain (from t1048/chain1048l.sh): one broker job of 600 s a clip length on blx04, preemptable, never 1200, one
# model load a job: s10 (243 frames) then s4 (107 frames). A job that was preempted or ended by its own time budget
# (exit 7) leaves its clips and the label's next job resumes; at most MAXJOBS jobs that started.
#   chain1065.sh <commit> <name> <rounds> <label>...
#   launched with: ttp detach <name> --idle-ok "waits on the blx04 broker" -- ...
# Results: <name>.results (PST), one line a job; <name>.done holds the exit code at the end. The minute a label's
# clips are all on disk, post1065.py posts its time split as a `result:` note (step 3; once a label: split-<label>.posted).
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1065; P=/home/smarton/fasth3/tt-metal/tt-project
SHA=${1:?commit}; N=${2:?name}; ROUNDS=${3:?rounds}; shift 3; LABELS="$*"; S=${SHA:0:12}
MAXJOBS=3
export FH_URGENT_TASK=t1065
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "${D:?}/${N:?}.done"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60
CHAIN_PLAN=$((ROUNDS * $#))
FAIL=0; JOBS=0; IDS=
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
clips() { ls $R/out/$S-$1/*.mp4 2>/dev/null | grep -vc tmp || true; }
post() {  # the split note of a label whose clips are all there (step 3); a failure is said, never fatal
  local label=$1
  [ -e $R/out/$S-$label/done ] || return 0
  [ -e $D/post1065.py ] || { say "$label: no post1065.py yet, the split note is not posted"; return 0; }
  if python3 $D/post1065.py $S $label --post >> $D/$N.log 2>&1; then say "$label: split note posted"; else say "$label: post1065.py failed (see $N.log), the split note is not posted"; fi
}
job() {  # job <label> <round>: one broker job that started; one cancelled in the queue or expired never started and is submitted again
  local label=$1 round=$2 t=0 rc L hold n ev
  while [ $t -lt 30 ]; do
    t=$((t + 1))
    bash $D/run1065.sh "$SHA" $label check >> $D/$N.log 2>&1 || { say "$label.r$round.$t input check failed (nothing submitted): $(tail -2 $D/$N.log | head -1)"; FAIL=13; return 1; }
    rc=0; chain_job $label.r$round.$t $D/blx04-submit.sh $D/spec-$label.txt < /dev/null || rc=$?
    L=; [ -z "$CHAIN_JOB_ID" ] || L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
    if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
      hold=$(running_id); n=0
      say "$label.r$round.$t job=$CHAIN_JOB_ID cancelled in the queue (no try); waits for job ${hold:-none} to end"
      while [ -n "$hold" ] && [ "$(running_id)" = "$hold" ] && [ $n -lt 90 ]; do n=$((n + 1)); sleep 60; done
      continue
    fi
    if [ "$CHAIN_JOB_STATUS" = expired ]; then say "$label.r$round.$t job=$CHAIN_JOB_ID expired in the queue with a host reboot (no try)"; continue; fi
    [ -n "$CHAIN_JOB_ID" ] || { say "$label.r$round.$t no job (chain_job rc=$rc): nothing ran"; FAIL=12; return 1; }
    JOBS=$((JOBS + 1)); IDS="$IDS $CHAIN_JOB_ID"
    if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 5 || echo 120)); then
      printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t1065-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
      FAIL=99; return 1
    fi
    say "$label job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc clips=$(clips $label) done=$([ -e $R/out/$S-$label/done ] && echo yes || echo no) jobs_ran=$JOBS box=blx04"
    post $label
    [ "$CHAIN_JOB_EXIT" = 0 ] && return 0
    [ "$CHAIN_JOB_EXIT" = 7 ] && return 0  # out of time by its own budget: the label's next job resumes
    if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; then sleep 120; return 0; fi  # a user's job took the box (users go first)
    echo "$label: job $CHAIN_JOB_ID exit $CHAIN_JOB_EXIT status $CHAIN_JOB_STATUS" > $D/$N.off-$label
    return 0  # a real failure: this label gets no further job; the other label goes on
  done
  return 0
}
ttp obligation progress o350 "t1065 stream clip split and dense-steps arms (chain $N: $LABELS, 600 s jobs, blx04 broker): submitting the first job $(now); job files $D" >> $D/$N.log 2>&1 || true
rm -f $D/$N.off-*
for round in $(seq 1 $ROUNDS); do
  for label in $LABELS; do
    [ -e $R/out/$S-$label/done ] && continue
    [ -e $D/$N.off-$label ] && continue
    [ $JOBS -lt $MAXJOBS ] || { say "$label: $JOBS jobs ran, no further job (cap $MAXJOBS)"; continue; }
    job $label $round || break 2
  done
done
[ $FAIL != 99 ] || exit 0
left=; for label in $LABELS; do [ -e $R/out/$S-$label/done ] || left="$left $label($(clips $label) clips)"; done
k=result; [ -z "$left" ] || k=failure
say "chain end: jobs$IDS fail=$FAIL not complete:${left:- none}"
ttp progress report $k --key t1065-$N "chain $N at $S: blx04 jobs$IDS; $(for l in $LABELS; do printf '%s %s clips; ' $l $(clips $l); done)not complete:${left:- none}; fail=$FAIL" || true
