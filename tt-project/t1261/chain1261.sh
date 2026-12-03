#!/bin/bash
# chain1261.sh <name> <label> <plan> [<optional plan>|-] [<max jobs, default 3>]   (from task #1123's chain1123s.sh)
# The device jobs of task #1261 on blx04's broker: run1261.sh <ltx-rt commit> <label> 570 <plan> <optional plan>
# (600 s, preemptable), at most 3 jobs in all (the spec's limit, the leaf-writing job included). The first job that
# misses the label's own transformer leaf converts and writes it and ends by its clock (exit 7); the next one renders
# the plan (the driver skips kept clips). A job a preempt or a kill ended is followed by one more if a job is left.
# A job cancelled or expired in the queue never started and is no try. No export and no notify here: post1261.sh
# reads the kept clips afterwards. After each submit one `ttp note "LINE: ..."` (the spec's line rule).
# The chain's state, log and spec are in chains/ beside this script.
# Launch: ttp detach --idle-ok "waits on the blx04 broker" <name> -- bash chain1261.sh <name> <label> <plan> ...
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1123; T=/home/smarton/fasth3/data/t1261; C=$D/chains
P=/home/smarton/fasth3/tt-metal/tt-project
N=${1:?name}; LABEL=${2:?label}; PLAN=${3:?plan}; OPT=${4:--}; MAXJOBS=${5:-3}; CAP=3
SHA=$(cat $R/tree-b6a097564b9a/COMMIT); RUN=run1261.sh
source $P/harness/templates/chain/chainlib.sh
mkdir -p $C $T/tmp
M=$C/$N.done; rm -f "$M"
CHAIN_STATE=$C/$N.state; CHAIN_LOG=$C/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1
FAIL=0; noleaf=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $C/$N.results; }
state() { echo "$(ls $T/out/$LABEL/*.json 2>/dev/null | grep -c . || true) clips kept under $LABEL"; }
ran_all() { cat $C/*.ran 2>/dev/null | sort -u | grep -c . || true; }
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
running_id() { tt-device-mcp status 2>/dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } r && $1 ~ /^[0-9]+$/ { print $1; exit }'; }
line() {  # the job's place in blx04's line and the FastH3 jobs ahead of it
  tt-device-mcp status 2>/dev/null | awk -v id="$1" '
    function task(s) { return match(s, /fasth3\/tt-metal\/tt-project\/t[0-9]+/) ? " (FastH3 task " substr(s, RSTART + 28, RLENGTH - 28) ")" : "" }
    /^RUNNING/ { s = "r"; next } /^QUEUED/ { s = "q"; next } /^RECENT/ { s = "" }
    s == "r" && $1 ~ /^[0-9]+$/ { if ($1 == id) { mine = 1 } else { run = $1; if (task($0) != "") ahead = ahead " " $1 task($0) " running;" } }
    s == "q" && $2 ~ /^[0-9]+$/ { if ($2 == id) { pos = $1; f = 1; exit } if (task($0) != "") ahead = ahead " " $2 task($0) " waiting;"; n++ }
    END { if (mine) print "running now, nothing ahead"; else if (f) print "position " pos " in the queue" (run ? " behind running job " run : "") ", FastH3 jobs ahead:" (ahead ? ahead : " none"); else print "not in the queue any more (started or ended)" }'
}
submit() {  # the submit script, and the LINE note the moment the broker has the job
  local out rc=0 id
  out=$($D/blx04-submit.sh "$1" 2>&1) || rc=$?
  printf '%s\n' "$out"
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  [ -z "$id" ] || ttp note "LINE: task #1261 blx04 job $id ($LABEL; plan $PLAN; optional $OPT) accepted $(now): $(line "$id")" >> $C/$N.log 2>&1 || true
  return $rc
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; FAIL=11; exit 0; }
  sleep 120; done
k=$(cut -f1 $CHAIN_STATE 2>/dev/null | grep -E "^$N\.[0-9]+$" | sort -u | grep -c . || true); k=${k:-0}
# a key a stop left without its end is taken up again by chain_job, not submitted twice
case "$(tail -1 $CHAIN_STATE 2>/dev/null | cut -f2)" in job | pending) k=$((k - 1)) ;; esac
spec=$C/spec-$N.txt
printf 'ID=t1261-%s\nTASK=t1261\nCONFIG=t1261-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/%s %s %s 570 %s %s\n' \
  $N $LABEL $T $P/t636/env636.yaml $D $RUN "$SHA" $LABEL "$PLAN" "$OPT" > $spec.tmp && mv $spec.tmp $spec
while :; do
  [ "$(ran_all)" -lt "$MAXJOBS" ] && [ "$(ran_all)" -lt "$CAP" ] || { say "job cap of the task reached ($(ran_all) jobs): $(state)"; FAIL=17; break; }
  CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0; t=0
  while [ $t -lt 30 ]; do  # one job that starts; a cancel or an expiry in the queue is no try
    t=$((t + 1)); k=$((k + 1))
    bash $D/$RUN "$SHA" $LABEL check "$PLAN" "$OPT" >> $C/$N.log 2>&1 || { say "$N.$k input check failed (nothing submitted): $(tail -1 $C/$N.log)"; FAIL=13; exit 0; }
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
  new=1; grep -qx "$CHAIN_JOB_ID" $C/$N.ran 2>/dev/null && new=0
  echo "$CHAIN_JOB_ID" >> $C/$N.ran
  if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 5 || echo 60)); then
    printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $C/$N.safety_stop
    say "device fault after our job $CHAIN_JOB_ID: stopped, no retry"
    FAIL=99; exit 0
  fi
  why=; [ ! -s $T/out/$LABEL/stopped ] || why=" ($(head -c 300 $T/out/$LABEL/stopped | tr '\n' ' '))"
  if [ $new = 1 ]; then
    say "$N.$k job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04: $(state)$why"
    ttp note "task #1261 $N: blx04 job $CHAIN_JOB_ID ($LABEL) ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): $(state)" >> $C/$N.log 2>&1 || true
  fi
  ttp progress report result --key "$N.$k" "blx04 job $CHAIN_JOB_ID ($LABEL) exit $CHAIN_JOB_EXIT: $(state)" >> $C/$N.log 2>&1 || true
  if [ "$CHAIN_JOB_EXIT" = 0 ]; then  # the job ended by itself: all kept, or the leaf job, or a plan that did not fit
    [ ! -e $T/out/$LABEL/done ] || break
    if grep -q 'not written' $T/out/$LABEL/stopped 2>/dev/null; then
      noleaf=$((noleaf + 1))
      [ $noleaf -lt 2 ] || { say "the leaf was not written in two jobs: it does not fit one job on this path; chain stops"; FAIL=14; break; }
    fi
    say "job $CHAIN_JOB_ID ended by itself, the plan not all kept$why: one more job goes on if a job is left"; continue
  fi
  if [ "$CHAIN_JOB_EXIT" = 7 ]; then say "job $CHAIN_JOB_ID wrote the leaf or kept part of its plan: one more job renders the rest if a job is left"; continue; fi
  if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; then
    say "job $CHAIN_JOB_ID ended by a preempt or a kill (status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT): retried once if a job is left"
    sleep 120  # users go first: the next job waits its turn
    continue
  fi
  FAIL=1; say "job $CHAIN_JOB_ID ended ${CHAIN_JOB_EXIT:-unsubmitted}: chain stops, no retry"; break
done
say "chain done fail=$FAIL jobs=$(ran_all): $(state)"
