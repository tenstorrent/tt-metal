#!/bin/bash
# chain1491.sh <name> <block> [<block> ...]     (block: <label>=<plan>, see run1491.sh)
# Task 1491: ONE named job on blx04's broker (600 s, preemptable): run1491.sh 570 <blocks>. A simpler copy of
# tt-project/t1474/chain1474.sh: no follow-up job from here (the task's plan is at most 7 jobs, counted over every
# chain's .ran file; a resume is a new chain call by the worker). The submit goes through this folder's
# blx04-submit.sh and chain_job, so a rerun after a reboot adopts the recorded job instead of submitting it again.
# Launch: ttp detach <name> --idle-ok "waits on the blx04 broker" -- bash tt-project/t1491/chain1491.sh <name> <blocks>
# Writes <name>.done with the job's exit code (75 when the driver was ended from outside), <name>.log, <name>.state.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project
N=${1:?name}; shift; [ $# -ge 1 ] || { echo "no block"; exit 2; }
CAP=7
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; mv -f "$M" "$M.old" 2>/dev/null || true
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1
FAIL=0; ENDED=0; trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; [ $rc != 0 ] || [ $ENDED = 1 ] || rc=75; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
ran_all() { cat $D/*.ran 2>/dev/null | sort -u | grep -c . || true; }
submit() {  # the submit script, and a note the moment the broker has the job
  local out rc=0 id why
  out=$($D/blx04-submit.sh "$1" 2>&1) || rc=$?
  printf '%s\n' "$out"
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  if [ -n "$id" ]; then
    : > $D/$N.refused; echo "$id" >> $D/$N.ran
    ttp note "LINE: task #1491 $N: blx04 job $id (blocks $BLOCKS) submitted $(now), 600 s preemptable" >> $D/$N.log 2>&1 || true
  else
    why=$(printf '%s\n' "$out" | tail -1 | cut -c1-200)
    if [ "$why" != "$(cat $D/$N.refused 2>/dev/null)" ]; then
      echo "$why" > $D/$N.refused
      ttp note "LINE: task #1491 $N: the blx04 submit waits (rc $rc): $why; it retries every 60 s $(now)" >> $D/$N.log 2>&1 || true
    fi
  fi
  return $rc
}
BLOCKS="$*"
[ "$(ran_all)" -lt $CAP ] || { echo "$N: the task's cap of $CAP jobs is used" >> $D/$N.log; FAIL=9; exit 9; }
spec=$D/$N.spec
printf 'ID=flash-t1491-%s\nTASK=t1491\nCONFIG=flash-t1491-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1491.sh 570 %s\n' \
  "$N" "$N" "$D" "$P/t636/env636.yaml" "$D" "$BLOCKS" > $spec
rc=0; chain_job $N.1 submit $spec || rc=$?
echo "$N: job ${CHAIN_JOB_ID:-none} status ${CHAIN_JOB_STATUS:-?} exit ${CHAIN_JOB_EXIT:-?} (chain_job rc $rc) $(now)" >> $D/$N.log
FAIL=${CHAIN_JOB_EXIT:-$rc}; case $FAIL in ''|*[!0-9]*) FAIL=1 ;; esac
[ $rc = 0 ] || [ "$FAIL" != 0 ] || FAIL=1
ENDED=1
exit $FAIL
