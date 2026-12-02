#!/bin/bash
# chain1159.sh <name> <label> <plan> [<max jobs, default 3>]
# One named job of task #1159 on blx04's broker, with task #1143's job script, driver and export step as they are
# (tt-project/t1143: run1143.sh <ltx-rt commit> <label> 570 <plan> -, 600 s, preemptable): the 6 s step-cache pair of
# one 50-step build, both arms in one load (arm a as the tree runs it, arm n with MINIMAX_H3_STEP_CACHE=0 on the
# request), on the landed head 4e1ea29b1714. A job that kept only part of its plan (exit 7), or that a preempt or a
# kill ended, is followed by one more that renders the rest (the driver skips kept clips). A job cancelled or expired
# in the queue never started and is no try. After each job post1143.py exports the kept clips (crf 17) into
# /home/smarton/fasth3/private/full-steps with their difference videos and measures (CPU, through fasth3-cpu), and
# the clip paths go to the user by ttp notify (the spec: each result the minute it exists, clip paths first).
# Launch: ttp detach --idle-ok "waits on the blx04 broker" <name> -- bash chain1159.sh <name> <label> <plan>
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1143; P=/home/smarton/fasth3/tt-metal/tt-project
S=$P/t1143; OUT=/home/smarton/fasth3/private/full-steps
N=${1:?name}; LABEL=${2:?label}; PLAN=${3:?plan}; MAXJOBS=${4:-3}; CAP=9; OPT=-
SHA=4e1ea29b1714b0c15ccbcf8f19fb4981a3c03b08; RUN=run1143.sh
HEAD_URL=https://github.com/tenstorrent/tt-metal/commit/${SHA:0:12}
export FH_URGENT_TASK=t1159
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
names() { local t; for t in ${PLAN//,/ }; do echo "${LABEL%%.*}-$t"; done; }
state() { local n k=0; for n in $(names); do [ ! -s $R/out/$LABEL/$n.json ] || k=$((k + 1)); done; echo "$k of $(names | grep -c .) clips kept ($LABEL: $PLAN)"; }
ran() { sort -u $D/$N.ran 2>/dev/null | grep -c . || true; }
ran_all() { cat $D/*.ran 2>/dev/null | sort -u | grep -c . || true; }
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
running_id() { tt-device-mcp status 2>/dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } r && $1 ~ /^[0-9]+$/ { print $1; exit }'; }
place() { tt-device-mcp status 2>/dev/null | awk -v id="$1" '/^QUEUED/ { q = 1; next } /^RECENT/ { q = 0 } q && $2 == id { print $1; f = 1; exit } END { if (!f) print "0 (running or ended)" }'; }
submit() {  # the submit script, and a note the moment the broker has the job
  local out rc=0 id
  out=$($S/blx04-submit.sh "$1" 2>&1) || rc=$?
  printf '%s\n' "$out"
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  [ -z "$id" ] || ttp note "task #1159 $N: blx04 job $id ($LABEL on ltx-rt $HEAD_URL; plan $PLAN) submitted $(now), place $(place "$id") in line, 600 s preemptable" >> $D/$N.log 2>&1 || true
  return $rc
}
post() {  # export of what the label has kept so far (CPU; one at a time through fasth3-cpu)
  (cd $R/tmp && $P/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I $S/post1143.py $LABEL) >> $D/$N.post.log 2>&1 || echo "post rc=$? $(now)" >> $D/$N.post.log
  touch $D/$N.exported
}
tell() {  # the clip paths to the user, once per clip, the minute its export exists
  local n new=
  for n in $(names); do
    [ -s $OUT/clips/$n.mp4 ] && ! grep -qx "$n" $D/$N.told 2>/dev/null || continue
    new="$new $OUT/clips/$n.mp4"; echo "$n" >> $D/$N.told
  done
  [ -n "$new" ] || return 0
  ttp notify --severity normal "task #1159, 6 s 50-step step-cache pair of $LABEL on ltx-rt $HEAD_URL (blx04 job $CHAIN_JOB_ID, ended $(now)): clips$new (-a- is as the tree runs it, step cache 0.06276; -n- is the same start noise with MINIMAX_H3_STEP_CACHE=0). Readings and the verdict follow." >> $D/$N.log 2>&1 || true
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; FAIL=11; exit 0; }
  sleep 120; done
k=$(cut -f1 $CHAIN_STATE 2>/dev/null | grep -E "^$N\.[0-9]+$" | sort -u | grep -c . || true); k=${k:-0}
# a key a stop left without its end is taken up again by chain_job, not submitted twice
case "$(tail -1 $CHAIN_STATE 2>/dev/null | cut -f2)" in job | pending) k=$((k - 1)) ;; esac
spec=$D/spec-$N.txt
printf 'ID=t1159-%s\nTASK=t1159\nCONFIG=t1159-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/%s %s %s 570 %s %s\n' \
  $N $LABEL $R $P/t636/env636.yaml $S $RUN "$SHA" $LABEL "$PLAN" "$OPT" > $spec.tmp && mv $spec.tmp $spec
while :; do
  [ "$(ran)" -lt "$MAXJOBS" ] || { say "job cap $MAXJOBS of $N reached: $(state)"; FAIL=16; break; }
  [ "$(ran_all)" -lt "$CAP" ] || { say "job cap $CAP of the task reached: $(state)"; FAIL=17; break; }
  CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0; t=0
  while [ $t -lt 30 ]; do  # one job that starts; a cancel or an expiry in the queue is no try
    t=$((t + 1)); k=$((k + 1))
    bash $S/$RUN "$SHA" $LABEL check "$PLAN" "$OPT" >> $D/$N.log 2>&1 || { say "$N.$k input check failed (nothing submitted): $(tail -1 $D/$N.log)"; FAIL=13; exit 0; }
    rc=0; chain_job $N.$k submit $spec < /dev/null || rc=$?
    L=; [ -z "$CHAIN_JOB_ID" ] || L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
    if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
      hold=$(running_id); n=0
      say "$N.$k job=$CHAIN_JOB_ID cancelled in the queue (no try); waits for job ${hold:-none} to end"
      while [ -n "$hold" ] && [ "$(running_id)" = "$hold" ] && [ $n -lt 90 ]; do n=$((n + 1)); sleep 60; done
      continue
    fi
    if [ "$CHAIN_JOB_STATUS" = expired ]; then say "$N.$k job=$CHAIN_JOB_ID expired in the queue with a host reboot (no try)"; continue; fi
    started=1; break
  done
  [ $started = 1 ] || { say "$N: no job started in $t submits"; FAIL=12; break; }
  [ -n "$CHAIN_JOB_ID" ] || { say "$N.$k: no job id (rc=$rc): chain stops"; FAIL=12; break; }
  new=1; grep -qx "$CHAIN_JOB_ID" $D/$N.ran 2>/dev/null && new=0
  echo "$CHAIN_JOB_ID" >> $D/$N.ran
  if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 5 || echo 60)); then
    printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
    say "device fault after our job $CHAIN_JOB_ID: stopped, no retry"
    FAIL=99; post; tell; exit 0
  fi
  # the label's folder is shared by the chains of one build: this chain's own clips say how its job ended
  left=0; for c in $(names); do [ -s $R/out/$LABEL/$c.json ] || left=1; done
  if [ $new = 1 ]; then
    say "$N.$k job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04: $(state)"
    ttp note "task #1159 $N: blx04 job $CHAIN_JOB_ID ($LABEL) ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): $(state)" >> $D/$N.log 2>&1 || true
  fi
  post; tell
  ttp progress report result --key "$N.$k" "blx04 job $CHAIN_JOB_ID ($LABEL) exit $CHAIN_JOB_EXIT: $(state); exported to $OUT" >> $D/$N.log 2>&1 || true
  [ $left = 1 ] || break
  if [ "$CHAIN_JOB_EXIT" = 7 ] || [ "$CHAIN_JOB_EXIT" = 0 ]; then say "job $CHAIN_JOB_ID kept part of its plan: one more job renders the rest if a job is left"; continue; fi
  if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; then
    say "job $CHAIN_JOB_ID ended by a preempt or a kill (status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT): retried once if a job is left"
    sleep 120  # users go first: the next job waits its turn
    continue
  fi
  FAIL=1; say "job $CHAIN_JOB_ID ended ${CHAIN_JOB_EXIT:-unsubmitted}: chain stops, no retry"; break
done
say "chain done fail=$FAIL jobs=$(ran): $(state)"
