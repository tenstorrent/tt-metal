#!/bin/bash
# chain1257.sh <name> <run script in this folder> <commit>
# One job of task #1257 on blx04's broker: <run script> <commit> 570 (600 s, preemptable, one model load).
# No retry: the task has 2 jobs in all (counted over every chain's .ran file). A job cancelled or expired in the
# queue never started and is no try; nor is one the broker dropped before our script printed a line (3 times at most).
# Launch: ttp detach <name> --idle-ok "waits on the blx04 broker" -- bash chain1257.sh <name> <run script> <commit>
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1257; P=/home/smarton/fasth3/tt-metal/tt-project
N=${1:?name}; RUN=${2:?run script}; SHA=${3:?commit}; CAP=2
export FH_URGENT_TASK=t1257
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1
FAIL=0; nostart=0; FAULTS='fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl'
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
ran_all() { cat $D/*.ran 2>/dev/null | sort -u | grep -c . || true; }
running_id() { tt-device-mcp status 2>/dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } r && $1 ~ /^[0-9]+$/ { print $1; exit }'; }
place() { tt-device-mcp status 2>/dev/null | awk -v id="$1" '/^QUEUED/ { q = 1; next } /^RECENT/ { q = 0 } q && $2 == id { print $1; f = 1; exit } END { if (!f) print "0 (running or ended)" }'; }
ahead() {  # FastH3 jobs running or in line before ours
  tt-device-mcp status 2>/dev/null | awk -v id="$1" '/^RUNNING/ { s = 1; next } /^QUEUED/ { s = 2; next } /^RECENT/ { s = 0 }
    s == 2 && $2 == id { exit } s && /fasth3\/tt-metal\/tt-project\/t[0-9]+\// { n++ } END { print n + 0 }'; }
submit() {  # the submit script, and the LINE note the moment the broker has the job
  local out rc=0 id
  out=$($D/blx04-submit.sh "$1" 2>&1) || rc=$?
  printf '%s\n' "$out"
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  [ -z "$id" ] || ttp note "LINE: task #1257 $N blx04 job $id, position $(place "$id"), our jobs ahead $(ahead "$id") ($(now), $RUN ${SHA:0:12}, 600 s preemptable)" >> $D/$N.log 2>&1 || true
  return $rc
}
k=$(cut -f1 $CHAIN_STATE 2>/dev/null | grep -E "^$N\.[0-9]+$" | sort -u | grep -c . || true); k=${k:-0}
case "$(tail -1 $CHAIN_STATE 2>/dev/null | cut -f2)" in job | pending) k=$((k - 1)) ;; esac
spec=$D/spec-$N.txt
printf 'ID=t1257-%s\nTASK=t1257\nCONFIG=t1257-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/%s %s 570\n' \
  $N $N $R $P/t636/env636.yaml $D $RUN "$SHA" > $spec.tmp && mv $spec.tmp $spec
[ "$(ran_all)" -lt "$CAP" ] || { say "job cap $CAP of the task reached: nothing submitted"; FAIL=17; exit 0; }
CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0; t=0
while [ $t -lt 30 ]; do  # one job that starts; a cancel or an expiry in the queue is no try
  t=$((t + 1)); k=$((k + 1))
  bash $D/$RUN "$SHA" check >> $D/$N.log 2>&1 || { say "$N.$k input check failed (nothing submitted): $(tail -1 $D/$N.log)"; FAIL=13; exit 0; }
  rc=0; chain_job $N.$k submit $spec < /dev/null || rc=$?
  L=; [ -z "$CHAIN_JOB_ID" ] || L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
  if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
    hold=$(running_id); n=0
    say "$N.$k job=$CHAIN_JOB_ID cancelled in the queue (no try); waits for job ${hold:-none} to end"
    while [ -n "$hold" ] && [ "$(running_id)" = "$hold" ] && [ $n -lt 90 ]; do n=$((n + 1)); sleep 60; done
    continue
  fi
  if [ "$CHAIN_JOB_STATUS" = expired ]; then say "$N.$k job=$CHAIN_JOB_ID expired in the queue with a host reboot (no try)"; continue; fi
  if [ "$CHAIN_JOB_EXIT" != 0 ] && [ -n "$CHAIN_JOB_ID" ] && [ $nostart -lt 3 ] && ! { [ -n "$L" ] && grep -aqE "(^|\\] )T1257|$FAULTS" "$L"; }; then
    nostart=$((nostart + 1))
    say "$N.$k job=$CHAIN_JOB_ID ended ${CHAIN_JOB_STATUS:-unknown} before our script ran (dropped from the line; no try, $nostart of 3)"
    sleep 120; continue
  fi
  started=1; break
done
[ $started = 1 ] || { say "$N: no job started in $t submits"; FAIL=12; exit 0; }
[ -n "$CHAIN_JOB_ID" ] || { say "$N.$k: no job id (rc=$rc): chain stops"; FAIL=12; exit 0; }
echo "$CHAIN_JOB_ID" >> $D/$N.ran
sleep $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 5 || echo 60)
if [ -n "$L" ] && grep -aqE "$FAULTS" "$L"; then
  printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$(grep -aE "$FAULTS" "$L" | head -3)" > $D/$N.safety_stop
  say "device fault after our job $CHAIN_JOB_ID: stopped, no retry"; FAIL=99; exit 0
fi
O=$(ls -d $R/out/*/ 2>/dev/null | tr '\n' ' ')
why=; for s in $R/out/*/stopped; do [ ! -s "$s" ] || why="$why ($(head -c 300 "$s" | tr '\n' ' '))"; done
say "$N.$k job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04: $(ls $R/out/*/*.mp4 2>/dev/null | grep -c . || true) clips kept$why"
ttp note "task #1257 $N: blx04 job $CHAIN_JOB_ID ($RUN ${SHA:0:12}) ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS)$why" >> $D/$N.log 2>&1 || true
[ "$CHAIN_JOB_EXIT" = 0 ] || FAIL=1
say "chain done fail=$FAIL"
