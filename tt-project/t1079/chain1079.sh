#!/bin/bash
# t1079 chain: the render sweep (drive_t1079.py) as blx04 broker jobs of 600 s, preemptable, never 1200.
#   turbo-sw  the control pair first, then 8 arms x seeds 42, 43 on 10Eros-Max v1.0 Turbo (18 clips, one model load a job)
#   base-sw   base H3, 49 forwards, seeds 42, 43 (2 clips), its own jobs
# At most 3 started jobs a label (6 in all; the plan is 2 + 1 or 2): a job that ran out of time or was preempted
# (exit 7, killed) is resumed by the next one; a real failure ends that label. After each job the raw frames are
# exported (export1079.py) and deleted, so the data folder stays small.
#   chain1079.sh <commit> [name]   launched with: ttp detach <name> --idle-ok "waits on the blx04 broker" -- ...
# Results: <name>.results (PST); <name>.done holds the exit code at the end.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1079; P=/home/smarton/fasth3/tt-metal/tt-project
SHA=${1:?commit}; N=${2:-chain1079}; S=${SHA:0:12}
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
export FH_URGENT_TASK=t1079
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "${D:?}/${N:?}.done"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=4
FAIL=0; ALL=0; IDS=
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
clips() { ls $R/out/$S-$1/*-dense-*-c4-s4[23].mp4 2>/dev/null | grep -vc tmp || true; }
export_now() { (cd $P && $P/harness/bin/fasth3-cpu $PY -I $D/export1079.py >> $D/$N.log 2>&1) || say "export ended $? (see $N.log)"; }
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; FAIL=11; exit 0; }
  sleep 120; done
label() {  # label <label> <clips wanted>: its jobs; sets LFAIL
  local lab=$1 want=$2 O=$R/out/$S-$1 t=0 jobs=0 rc L
  LFAIL=0
  while [ ! -e $O/done ] && [ $jobs -lt 3 ] && [ $t -lt 12 ]; do
    t=$((t + 1))
    bash $D/run1079.sh "$SHA" $lab check >> $D/$N.log 2>&1 || { say "$lab.$t input check failed (nothing submitted): $(tail -2 $D/$N.log | head -1)"; LFAIL=13; break; }
    rc=0; chain_job $lab.$t $D/blx04-submit.sh $D/spec-$lab.txt < /dev/null || rc=$?
    L=; [ -z "$CHAIN_JOB_ID" ] || L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
    if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
      say "$lab.$t job=$CHAIN_JOB_ID cancelled in the queue (no try)"; sleep 300; continue; fi
    if [ "$CHAIN_JOB_STATUS" = expired ]; then say "$lab.$t job=$CHAIN_JOB_ID expired in the queue (no try)"; continue; fi
    [ -n "$CHAIN_JOB_ID" ] || { say "$lab.$t no job (chain_job rc=$rc): nothing ran"; LFAIL=12; break; }
    jobs=$((jobs + 1)); ALL=$((ALL + 1)); IDS="$IDS $CHAIN_JOB_ID"
    if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
      say "job $CHAIN_JOB_ID: device fault in the broker log: stopped, no retry"; LFAIL=99; break; fi
    say "$lab job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc clips=$(clips $lab) of $want jobs_ran=$jobs of 3 box=blx04"
    export_now
    [ "$CHAIN_JOB_EXIT" = 0 ] && break
    [ "$CHAIN_JOB_EXIT" = 7 ] && continue  # out of time by its own budget: the next job resumes
    if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; then sleep 120; continue; fi  # a user's job took the box
    LFAIL=1; break  # a real failure: no more jobs on the same fault
  done
  [ -e $O/done ] || [ $LFAIL != 0 ] || LFAIL=7  # three started jobs and still not all clips
  [ $LFAIL = 0 ] || FAIL=$LFAIL
  say "$lab ended fail=$LFAIL jobs_ran=$jobs clips=$(clips $lab) of $want"
}
label turbo-sw 18
# base H3 is its own model and job: it runs unless the box faulted or an input is missing
if [ $FAIL != 99 ] && [ $FAIL != 13 ] && [ $FAIL != 12 ]; then label base-sw 2; fi
export_now
say "chain done fail=$FAIL jobs_ran=$ALL ids=$IDS clips turbo=$(clips turbo-sw) base=$(clips base-sw)"
