#!/bin/bash
# chain1496.sh <name> <block> [<block> ...]     (block: <label>=<plan>, see run1496.sh)
# Task 1496: ONE named job on blx04's broker (600 s, preemptable): run1496.sh 570 <blocks>. A simpler copy of
# tt-project/t1491/chain1491.sh: no follow-up job from here (the task's plan is at most 2 jobs, counted over every
# chain's .ran file; a resume is a new chain call by the worker). The submit goes through this folder's
# blx04-submit.sh and chain_job, so a rerun after a reboot adopts the recorded job instead of submitting it again.
# Launch: ttp detach <name> --idle-ok "waits on the blx04 broker" -- bash tt-project/t1496/chain1496.sh <name> <blocks>
# Writes <name>.done with the job's exit code (75 when the driver was ended from outside), <name>.log, <name>.state.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project
N=${1:?name}; shift; [ $# -ge 1 ] || { echo "no block"; exit 2; }
CAP=2   # task 1496: at most 2 device jobs (one 10 s, one 15 s)
case $N in warm*) CAP=2; for b in "$@"; do case $b in ph1=*) ;; *) echo "$N: a warm-up chain takes only ph1 blocks"; exit 2;; esac; done ;;
  *) for b in "$@"; do case $b in ph1=*) echo "$N: ph1 is the warm-up block (chain name warm<k>)"; exit 2;; esac; done ;; esac
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; mv -f "$M" "$M.old" 2>/dev/null || true
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1
FAIL=0; ENDED=0; trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; [ $rc != 0 ] || [ $ENDED = 1 ] || rc=75; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
# the cap counts the profile jobs; a chain named warm<k> is the build-only warm-up (ph1 block), outside the cap: two at most
# (job 081, the first, ended at the SDPA program's compile before a kernel ran, so the fixed kernels need one more)
ran_all() { case $N in warm*) cat $D/warm*.ran 2>/dev/null;; *) ls $D/*.ran 2>/dev/null | grep -v "/warm[^/]*\.ran$" | xargs -r cat;; esac | sort -u | grep -c . || true; }
submit() {  # the submit script, and a note the moment the broker has the job
  local out rc=0 id why
  out=$($D/blx04-submit.sh "$1" 2>&1) || rc=$?
  printf '%s\n' "$out"
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  if [ -n "$id" ]; then
    : > $D/$N.refused; echo "$id" >> $D/$N.ran
    ttp note "LINE: task #1496 $N: blx04 job $id (blocks $BLOCKS) submitted $(now), 600 s preemptable" >> $D/$N.log 2>&1 || true
  else
    why=$(printf '%s\n' "$out" | tail -1 | cut -c1-200)
    if [ "$why" != "$(cat $D/$N.refused 2>/dev/null)" ]; then
      echo "$why" > $D/$N.refused
      ttp note "LINE: task #1496 $N: the blx04 submit waits (rc $rc): $why; it retries every 60 s $(now)" >> $D/$N.log 2>&1 || true
    fi
  fi
  return $rc
}
BLOCKS="$*"
[ "$(ran_all)" -lt $CAP ] || { echo "$N: the task's cap of $CAP jobs is used" >> $D/$N.log; FAIL=9; exit 9; }
spec=$D/$N.spec
printf 'ID=flash-t1496-%s\nTASK=t1496\nCONFIG=flash-t1496-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1496.sh 570 %s\n' \
  "$N" "$N" "$D" "$P/t636/env636.yaml" "$D" "$BLOCKS" > $spec
rc=0; chain_job $N.1 submit $spec || rc=$?
echo "$N: job ${CHAIN_JOB_ID:-none} status ${CHAIN_JOB_STATUS:-?} exit ${CHAIN_JOB_EXIT:-?} (chain_job rc $rc) $(now)" >> $D/$N.log
FAIL=${CHAIN_JOB_EXIT:-$rc}; case $FAIL in ''|*[!0-9]*) FAIL=1 ;; esac
[ $rc = 0 ] || [ "$FAIL" != 0 ] || FAIL=1
ENDED=1
exit $FAIL
