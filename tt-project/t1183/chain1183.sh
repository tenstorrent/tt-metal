#!/bin/bash
# chain1183.sh: follows task #1183's one job on blx04's broker (both arms, 20 and 30 steps, in one model load:
# run1183.sh <ltx-rt commit> v1n.d 570 ex4s-10-f19-d-s44,ex4s-10-f29-d-s44; 600 s, preemptable). Job 307 was
# submitted by hand before this driver existed: s2030.state names it as key s2030.1 (chainlib's own line format),
# so chain_job adopts it and never submits it twice. A job that kept only part of its plan (exit 7), or that a
# preempt or a kill ended, is followed by one more that renders the rest (the driver skips kept clips): at most 3
# jobs in all (the task's cap: 3 jobs, 30 box-minutes). A cancel or an expiry in the queue, a device fault or any
# other exit stops the chain for the worker to judge. After each job post1183.py exports the kept clips (crf 17)
# and tells the user of each new clip; once both arms are kept it runs the measures, difference videos, crops,
# table and page (CPU, through fasth3-cpu). Nothing here judges the clips.
# Launch: ttp detach chain1183 --idle-ok "waits on the blx04 broker" -- bash chain1183.sh
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1183; P=/home/smarton/fasth3/tt-metal/tt-project
N=s2030; LABEL=v1n.d; PLAN=ex4s-10-f19-d-s44,ex4s-10-f29-d-s44; MAXJOBS=3
SHA=$(cat $R/tree-4e1ea29b1714/COMMIT)
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=60; CHAIN_SUBMIT_WAIT=120; CHAIN_PLAN=1
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
kept() { ls $R/out/$LABEL/v1n-ex4s-10-f19-d-s44.json $R/out/$LABEL/v1n-ex4s-10-f29-d-s44.json 2>/dev/null | grep -c . || true; }
state() { echo "$(kept) of 2 arms kept"; }
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
place() { tt-device-mcp status 2>/dev/null | awk -v id="$1" '/^QUEUED/ { q = 1; next } /^RECENT/ { q = 0 } q && $2 == id { print $1; f = 1; exit } END { if (!f) print "0 (running or ended)" }'; }
submit() {  # the submit script, and a note the moment the broker has the job
  local out rc=0 id
  out=$($D/blx04-submit.sh "$1" 2>&1) || rc=$?
  printf '%s\n' "$out"
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  [ -z "$id" ] || ttp note "task #1183: blx04 job $id (ErosMax full at 20 and 30 steps on ltx-rt ${SHA:0:12}; the arms still missing of $PLAN) submitted $(now), place $(place "$id") in line, 600 s preemptable" >> $D/$N.log 2>&1 || true
  return $rc
}
post() {  # CPU; one at a time through fasth3-cpu
  (cd $R/tmp && $P/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I $D/post1183.py "$@") >> $D/$N.post.log 2>&1 || echo "post $* rc=$? $(now)" >> $D/$N.post.log
}
k=0
while :; do
  k=$((k + 1))
  [ $k -le $MAXJOBS ] || { say "job cap $MAXJOBS reached: $(state)"; FAIL=16; break; }
  if [ $k -gt 1 ] && [ -z "$(_chain_last $N.$k)" ]; then  # a new job: the box is ready and the inputs still check
    n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
      n=$((n + 1)); [ $n -le 60 ] || { say "blx04 still held or not healthy after 2 h: job $k not submitted"; FAIL=11; break 2; }
      sleep 120; done
    bash $D/run1183.sh "$SHA" $LABEL check "$PLAN" >> $D/$N.log 2>&1 || { say "$N.$k input check failed (nothing submitted): $(tail -1 $D/$N.log)"; FAIL=13; break; }
  fi
  rc=0; chain_job $N.$k submit $D/spec-$N.txt < /dev/null || rc=$?
  [ -n "$CHAIN_JOB_ID" ] || { say "$N.$k: no job id (rc=$rc): chain stops"; FAIL=12; break; }
  new=1; grep -qx "$CHAIN_JOB_ID" $D/$N.ran 2>/dev/null && new=0
  echo "$CHAIN_JOB_ID" >> $D/$N.ran
  L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
  if [ "$CHAIN_JOB_STATUS" = expired ] || { [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; }; then
    say "$N.$k job=$CHAIN_JOB_ID $CHAIN_JOB_STATUS in the queue, never started: chain stops for the worker to resubmit"; FAIL=14; break
  fi
  if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 5 || echo 60)); then
    printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
    say "device fault after our job $CHAIN_JOB_ID: stopped, no retry"
    FAIL=99; post export; break
  fi
  why=; [ ! -s $R/out/$LABEL/stopped ] || why=" ($(head -c 300 $R/out/$LABEL/stopped | tr '\n' ' '))"
  if [ $new = 1 ]; then
    say "$N.$k job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04: $(state)$why"
    ttp note "task #1183: blx04 job $CHAIN_JOB_ID (ErosMax full at 20 and 30 steps) ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): $(state)$why" >> $D/$N.log 2>&1 || true
  fi
  post refs export
  if [ "$(kept)" -ge 1 ] && [ $new = 1 ]; then
    ttp obligation progress o426 "task #1183: blx04 job $CHAIN_JOB_ID ended $(now), $(state); clips exported under /home/smarton/fasth3/private/erosmax-full-ref/steps-20-30/clips/ (index.jsonl there)" >> $D/$N.log 2>&1 || true
  fi
  [ "$(kept)" -lt 2 ] || break
  if [ "$CHAIN_JOB_EXIT" = 0 ]; then FAIL=1; say "job $CHAIN_JOB_ID ended 0 with $(state): chain stops"; break; fi
  if [ "$CHAIN_JOB_EXIT" = 7 ]; then say "job $CHAIN_JOB_ID kept part of its plan: one more job renders the rest if a job is left"; continue; fi
  if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; then
    say "job $CHAIN_JOB_ID ended by a preempt or a kill (status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT): one more job if a job is left"
    sleep 120  # users go first: the next job waits its turn
    continue
  fi
  FAIL=1; say "job $CHAIN_JOB_ID ended ${CHAIN_JOB_EXIT:-unsubmitted}: chain stops, no retry"; break
done
if [ "$(kept)" -ge 1 ]; then
  post proof measure diff crops tcrops table page
  say "post stages ran for $(state): $(tail -1 $D/$N.post.log | cut -c1-200)"
fi
say "chain done fail=$FAIL jobs=$(sort -u $D/$N.ran 2>/dev/null | grep -c . || true): $(state)"
