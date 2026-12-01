#!/bin/bash
# t1092 chain: the two diagnostic jobs of drive_t1092.py on the blx04 broker, 600 s each, preemptable, never 1200.
#   turbo-49  10Eros-Max v1.0 Turbo at 49 forwards, seeds 42, 43 (2 clips, one model load)
#   base-lo   base H3 at 24 forwards, then at 8 forwards, seeds 42, 43 (4 clips, one model load)
# At most one started job a label (2 in all, the task's limit): a job that ran out of time, was preempted or failed
# is not run again; the clips it kept stand, the others are reported missing. A job cancelled or expired in the
# queue never started and is no try. No rank is added (no FH_URGENT_TASK): the jobs queue behind what is there.
# After each job the raw frames are exported (export1092.py) and deleted, so the data folder stays small.
#   chain1092.sh <commit> [name]   launched with: ttp detach <name> --idle-ok "waits on the blx04 broker" -- ...
# At the end the CPU-only measures of the new rows run (cpu1092.sh new, through fasth3-cpu).
# Results: <name>.results (PST); <name>.done holds the exit code at the end.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1092; P=/home/smarton/fasth3/tt-metal/tt-project
SHA=${1:?commit}; N=${2:-chain1092}; S=${SHA:0:12}
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
unset FH_URGENT_TASK
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "${D:?}/${N:?}.done"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=2
FAIL=0; ALL=0; IDS=
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
rep() { local k=$1 key=$2; shift 2; $P/harness/bin/ttp progress report "$k" --key "t1092-$key" "t1092 $*" > /dev/null 2>&1 || true; }  # kind key text
clips() { ls $R/out/$S-$1/*-dense-c4-s4[23].mp4 2>/dev/null | grep -vc tmp || true; }
export_now() { (cd $P && $P/harness/bin/fasth3-cpu $PY -I $D/export1092.py >> $D/$N.log 2>&1) || say "export ended $? (see $N.log)"; }
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; rep failure box "blx04 still held or not healthy after 8 h: nothing submitted"; FAIL=11; exit 0; }
  [ $((n % 15)) != 1 ] || rep refusal box "blx04 broker held or paused (fasth3-box-health), try $n"
  sleep 120; done
label() {  # label <label> <clips wanted>: its one job; sets LFAIL
  local lab=$1 want=$2 O=$R/out/$S-$1 t=0 jobs=0 rc L
  LFAIL=0
  while [ ! -e $O/done ] && [ $jobs -lt 1 ] && [ $t -lt 12 ]; do
    t=$((t + 1))
    bash $D/run1092.sh "$SHA" $lab check >> $D/$N.log 2>&1 || { say "$lab.$t input check failed (nothing submitted): $(tail -2 $D/$N.log | head -1)"; rep failure $lab "$lab input check failed, nothing submitted"; LFAIL=13; break; }
    rc=0; chain_job $lab.$t $D/blx04-submit.sh $D/spec-$lab.txt < /dev/null || rc=$?
    L=; [ -z "$CHAIN_JOB_ID" ] || L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
    if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
      say "$lab.$t job=$CHAIN_JOB_ID cancelled in the queue (no try)"; rep refusal $lab "blx04 job $CHAIN_JOB_ID ($lab) cancelled in the queue"; sleep 300; continue; fi
    if [ "$CHAIN_JOB_STATUS" = expired ]; then say "$lab.$t job=$CHAIN_JOB_ID expired in the queue (no try)"; rep refusal $lab "blx04 job $CHAIN_JOB_ID ($lab) expired in the queue"; continue; fi
    [ -n "$CHAIN_JOB_ID" ] || { say "$lab.$t no job (chain_job rc=$rc): nothing ran"; rep failure $lab "$lab: no job from chain_job (rc=$rc), nothing ran"; LFAIL=12; break; }
    jobs=$((jobs + 1)); ALL=$((ALL + 1)); IDS="$IDS $CHAIN_JOB_ID"
    if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
      say "job $CHAIN_JOB_ID: device fault in the broker log: stopped, no retry"; rep failure safety "device fault in the broker log of our job $CHAIN_JOB_ID: stopped, no retry"; LFAIL=99; break; fi
    say "$lab job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc clips=$(clips $lab) of $want box=blx04"
    export_now
    [ "$CHAIN_JOB_EXIT" = 0 ] && break
    if [ "$CHAIN_JOB_EXIT" = 7 ]; then LFAIL=7; break; fi  # out of time by its own budget: no second job
    if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; then LFAIL=8; break; fi  # another job took the box
    LFAIL=1; break
  done
  [ -e $O/done ] || [ $LFAIL != 0 ] || LFAIL=7
  [ $LFAIL = 0 ] || FAIL=$LFAIL
  say "$lab ended fail=$LFAIL jobs_ran=$jobs clips=$(clips $lab) of $want"
  if [ $LFAIL = 0 ]; then rep result $lab "blx04 job ${CHAIN_JOB_ID:-none} ($lab): all $want clips"
  else rep failure $lab "blx04 job ${CHAIN_JOB_ID:-none} ($lab): fail=$LFAIL exit=${CHAIN_JOB_EXIT:-none} status=${CHAIN_JOB_STATUS:-none} clips=$(clips $lab) of $want"; fi
}
label turbo-49 2
# base H3 is its own model and job: it runs unless the box faulted or an input is missing
if [ $FAIL != 99 ] && [ $FAIL != 13 ] && [ $FAIL != 12 ]; then label base-lo 4; fi
export_now
# the CPU-only measures of the new rows (pairs, whole-frame measures, background), so the wake only reads them
if ls /home/smarton/fasth3/private/fine-noise/file-or-forwards/clips/*-dense-c4-s4[23].mp4 > /dev/null 2>&1; then
  (cd $P/.. && bash $D/cpu1092.sh new >> $D/$N.cpu.log 2>&1) && say "measures of the new rows done" || say "measures of the new rows ended $? (see $N.cpu.log)"
fi
say "chain done fail=$FAIL jobs_ran=$ALL ids=$IDS clips turbo-49=$(clips turbo-49) base-lo=$(clips base-lo)"
