#!/bin/bash
# t1059 chain: one broker job a label on blx04 (600 s, preemptable, never 1200, one model load a job), at most 4
# jobs that started in all (the spec's limit). A job cancelled in the queue or expired with a host reboot never
# started and is submitted again; a job that ran is the label's only one.
#   chain1059.sh <commit> <name> <label>...
#   launched with: ttp detach <name> --idle-ok "waits on the blx04 broker" -- ...
# Results: <name>.results (PST), one line a job; <name>.done holds the exit code at the end. After each job the
# label's CPU step (post1059.sh: start noise copied out, frame-100 stills, whole-frame measures) starts beside the
# next job, through fasth3-cpu.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1059; P=/home/smarton/fasth3/tt-metal/tt-project
SHA=${1:?commit}; N=${2:?name}; shift 2; LABELS="$*"; S=${SHA:0:12}; MAXJOBS=4
export FH_URGENT_TASK=t1059
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "${D:?}/${N:?}.done"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60
CHAIN_PLAN=$#
FAIL=0; JOBS=0; IDS=
trap 'rc=$?; wait; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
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
job() {  # job <label>: one broker job that started
  local label=$1 t=0 rc L hold n ev
  while [ $t -lt 30 ]; do
    t=$((t + 1))
    bash $D/run1059.sh "$SHA" $label check >> $D/$N.log 2>&1 || { say "$label.$t input check failed (nothing submitted): $(tail -2 $D/$N.log | head -1)"; FAIL=13; return 1; }
    rc=0; chain_job $label.$t $D/blx04-submit.sh $D/spec-$label.txt < /dev/null || rc=$?
    L=; [ -z "$CHAIN_JOB_ID" ] || L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
    if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
      hold=$(running_id); n=0
      say "$label.$t job=$CHAIN_JOB_ID cancelled in the queue (not a started job); waits for job ${hold:-none} to end"
      while [ -n "$hold" ] && [ "$(running_id)" = "$hold" ] && [ $n -lt 90 ]; do n=$((n + 1)); sleep 60; done
      continue
    fi
    if [ "$CHAIN_JOB_STATUS" = expired ]; then say "$label.$t job=$CHAIN_JOB_ID expired in the queue with a host reboot (not a started job)"; continue; fi
    [ -n "$CHAIN_JOB_ID" ] || { say "$label.$t no job (chain_job rc=$rc): nothing ran"; FAIL=12; return 1; }
    JOBS=$((JOBS + 1)); IDS="$IDS $CHAIN_JOB_ID"
    if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t1059-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
      FAIL=99; return 1
    fi
    say "$label job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc clips=$(clips $label) done=$([ -e $R/out/$S-$label/done ] && echo yes || echo no) jobs_ran=$JOBS box=blx04"
    return 0
  done
  return 0
}
ttp obligation progress o278 "t1059 row 1 (chain $N: $LABELS, one 600 s job each, blx04 broker): submitting the first job $(now); rule: $D/RULE.txt" >> $D/$N.log 2>&1 || true
for label in $LABELS; do
  [ -e $R/out/$S-$label/done ] && continue
  [ $JOBS -lt $MAXJOBS ] || { say "$label: no job left ($JOBS of $MAXJOBS ran)"; continue; }
  job $label || break
  ( $P/harness/bin/fasth3-cpu bash $D/post1059.sh $S $label >> $D/$N.post.log 2>&1 || echo "post $label failed" >> $D/$N.results ) &
done
wait
[ $FAIL != 99 ] || exit 0
left=; for label in $LABELS; do [ -e $R/out/$S-$label/done ] || left="$left $label($(clips $label) clips)"; done
k=result; [ -z "$left" ] || k=failure
say "chain end: jobs$IDS fail=$FAIL not complete:${left:- none}"
ttp progress report $k --key t1059-$N "chain $N at $S: blx04 jobs$IDS; $(for l in $LABELS; do printf '%s %s clips; ' $l $(clips $l); done)not complete:${left:- none}; fail=$FAIL" || true
