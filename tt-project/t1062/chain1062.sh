#!/bin/bash
# t1062 chain: the recipe-audit arms (drive_t1062.py: ropefile, ctl, hfsig; 6 clips, one model load) as blx04 broker
# jobs of 600 s, preemptable, never 1200. At most 3 jobs that started: a job that ran out of time or was preempted
# (exit 7, killed) is resumed by the next one; a real failure ends the chain. Then the scoring (score1062.py) and the
# result notes, the rope-file arm first, each the minute it is scored.
#   chain1062.sh <commit> [name]   launched with: ttp detach <name> --idle-ok "waits on the blx04 broker" -- ...
# Results: <name>.results (PST); <name>.done holds the exit code at the end.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1062; P=/home/smarton/fasth3/tt-metal/tt-project
SHA=${1:?commit}; N=${2:-chain1062}; S=${SHA:0:12}; O=$R/out/$S-turbo-ra
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
export FH_URGENT_TASK=t1062
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "${D:?}/${N:?}.done"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=3
FAIL=0; JOBS=0; IDS=
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
clips() { ls $O/*-dense-*-c4-s4[23].mp4 2>/dev/null | grep -vc tmp || true; }
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; FAIL=11; exit 0; }
  sleep 120; done
t=0
while [ ! -e $O/done ] && [ $JOBS -lt 3 ] && [ $t -lt 12 ]; do
  t=$((t + 1))
  bash $D/run1062.sh "$SHA" turbo-ra check >> $D/$N.log 2>&1 || { say "turbo-ra.$t input check failed (nothing submitted): $(tail -2 $D/$N.log | head -1)"; FAIL=13; break; }
  rc=0; chain_job turbo-ra.$t $D/blx04-submit.sh $D/spec-turbo-ra.txt < /dev/null || rc=$?
  L=; [ -z "$CHAIN_JOB_ID" ] || L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
  if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
    say "turbo-ra.$t job=$CHAIN_JOB_ID cancelled in the queue (no try)"; sleep 300; continue; fi
  if [ "$CHAIN_JOB_STATUS" = expired ]; then say "turbo-ra.$t job=$CHAIN_JOB_ID expired in the queue (no try)"; continue; fi
  [ -n "$CHAIN_JOB_ID" ] || { say "turbo-ra.$t no job (chain_job rc=$rc): nothing ran"; FAIL=12; break; }
  JOBS=$((JOBS + 1)); IDS="$IDS $CHAIN_JOB_ID"
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    say "job $CHAIN_JOB_ID: device fault in the broker log: stopped, no retry"; FAIL=99; break; fi
  say "turbo-ra job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc clips=$(clips) of 6 jobs_ran=$JOBS of 3 box=blx04"
  [ "$CHAIN_JOB_EXIT" = 0 ] && break
  [ "$CHAIN_JOB_EXIT" = 7 ] && continue  # out of time by its own budget: the next job resumes
  if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; then sleep 120; continue; fi  # a user's job took the box
  FAIL=1; break  # a real failure: no more jobs on the same fault
done
[ "$(clips)" != 0 ] || { say "no clip on disk after $JOBS jobs (fail=$FAIL): nothing to score"; exit 0; }
cd $P
$P/harness/bin/fasth3-cpu $PY -I $D/score1062.py export >> $D/$N.log 2>&1 || say "export failed (see $N.log)"
result() {  # result <arm> <arms to measure first>
  $P/harness/bin/fasth3-score --py $D/score1062.py measure $2 >> $D/$N.log 2>&1 || say "measure $2 ended $? (see $N.log)"
  local out rows
  out=$($P/harness/bin/fasth3-cpu $PY -I $D/score1062.py note $1 2>> $D/$N.log) || true
  rows=$(echo "$out" | sed -n 's/^ROWS: //p' | tail -1)
  say "note $1: ${rows:-none (see $N.log)}"
  [ -z "$rows" ] || ttp note "result: ${rows:0:3300} blx04 jobs$IDS, scored $(now). Folder: /home/smarton/fasth3/private/fine-noise/recipe-audit" >> $D/$N.log 2>&1 || true
  ! echo "$out" | grep -q "^ABSENT: $1" || ttp note "result: ABSENT $1 (fur F at or below 2.13 on both seeds, lossless export; blx04 jobs$IDS, $(now))" >> $D/$N.log 2>&1 || true
}
result ropefile ropefile,ctl
result hfsig hfsig
ttp obligation progress o278 "t1062 recipe-audit arms scored $(now) (blx04 jobs$IDS): $(tail -2 $D/$N.results | cut -c1-600) Folder: /home/smarton/fasth3/private/fine-noise/recipe-audit" >> $D/$N.log 2>&1 || true
$P/harness/bin/fasth3-score --py $D/score1062.py sheets >> $D/$N.log 2>&1 || say "sheets ended $? (see $N.log)"
$P/harness/bin/fasth3-cpu $PY -I $D/score1062.py page >> $D/$N.log 2>&1 || say "page ended $? (see $N.log)"
say "chain done fail=$FAIL jobs_ran=$JOBS ids=$IDS clips=$(clips)"
