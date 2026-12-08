#!/bin/bash
# chain1538.sh <label> [<arms, default T,R,S>]
# The blx04 broker jobs of this task for one label: run1538.sh <label> 570 <arms>, TIMEOUT=600 (the cap of a device
# job on every box), preemptable. One job is one model load, then per arm a warm-up clip and the two kept clips. A job that ends
# with part of its plan (run1538.sh exit 7), or that the broker preempted or killed, is followed by one more under a
# new key: at most 2 submits (the task's cap of 2 device jobs). The run script keeps finished clips, so the next job renders only what is missing.
# Any other exit (2, 3 input; 6 the test) stops the chain. Before each submit run1538.sh's input check runs here
# (no device); a failed check stops the chain with nothing submitted.
# State: chain1538.state beside this script (chain_job adopts a recorded job after a relaunch; keys are
# <label>-<arms>.<n>, so the same label and arms launched again take the recorded results: use a new label for a new
# run). chain1538.results has one line a job. A file chain1538.stop beside this script stops the chain before its
# next submit. End: chain1538.done holds 0 or the fault.
# Launch: ttp detach chain1538 --idle-ok "waits on the blx04 broker" -- bash <this script> <label> <arms>
set -o pipefail
LABEL=${1:?label}; ARMS=${2:-T,R,S}
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1538
source $P/harness/templates/chain/chainlib.sh
M=$D/chain1538.done; rm -f $M
CHAIN_STATE=$D/chain1538.state; CHAIN_LOG=$D/chain1538.log; CHAIN_SSH=
FAIL=0; trap 'echo $FAIL > $M' EXIT
result_line() { echo "$(TZ=America/Toronto date '+%F %H:%M %Z') $*" >> $D/chain1538.results; }
kept() { echo "$(ls $R/out/$LABEL/*-clip[0-9].json 2>/dev/null | grep -c . || true) clips kept under $LABEL"; }
submit() {  # <spec>: the task's submit script; a note the moment the broker has the job
  local out rc=0 id
  out=$($D/blx04-submit.sh "$1" 2>&1) || rc=$?
  printf '%s\n' "$out"
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  [ -z "$id" ] || ttp note "task #1538 $KEY: blx04 job $id submitted ($(sed -n 's/^CMD=//p' "$1" | cut -c1-200)), 600 s preemptable" >> $CHAIN_LOG 2>&1 || true
  return $rc
}
SPEC=$D/spec-$LABEL.txt
mkdir -p $R || { FAIL=2; exit 2; }
printf 'ID=t1538-%s\nTASK=t1538\nCONFIG=t1538-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1538.sh %s 570 %s\n' \
  "$LABEL" "$LABEL" $R $P/t636/env636.yaml $D "$LABEL" "$ARMS" > $SPEC.tmp && mv $SPEC.tmp $SPEC || { FAIL=2; exit 2; }
ok=0
for t in 1 2; do
  KEY=$LABEL-${ARMS//,/}.$t; CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=
  [ ! -e $D/chain1538.stop ] || { FAIL=15; result_line "$KEY: chain1538.stop is there: nothing more submitted, $(kept)"; break; }
  bash $D/run1538.sh "$LABEL" check "$ARMS" >> $CHAIN_LOG 2>&1 ||
    { FAIL=13; result_line "$KEY: input check failed, nothing submitted: $(tail -1 $CHAIN_LOG | cut -c1-300)"; break; }
  rc=0; chain_job $KEY submit $SPEC < /dev/null || rc=$?
  why=; [ ! -s $R/out/$LABEL/stopped ] || why=" ($(head -c 300 $R/out/$LABEL/stopped | tr '\n' ' '))"
  result_line "$KEY job ${CHAIN_JOB_ID:-none} status ${CHAIN_JOB_STATUS:-unknown} exit ${CHAIN_JOB_EXIT:--} (chain_job rc $rc): $(kept)$why"
  case $rc in 11 | 14 | 255) FAIL=$rc; result_line "$KEY: chain stops (11 every submit refused, 14 unknown pending submit, 255 broker not reached)"; break ;; esac
  case "${CHAIN_JOB_EXIT:-}" in
  0) ok=1; break ;;
  7) result_line "$KEY: part of the plan is kept (exit 7): one more job renders the rest if a submit is left"; continue ;;
  2 | 3 | 6) FAIL=1; result_line "$KEY: exit ${CHAIN_JOB_EXIT} is the job's own input or test: not submitted again"; break ;;
  esac
  case "${CHAIN_JOB_STATUS:-}" in
  killed | preempted)
    result_line "$KEY: ended by a preempt or a kill (status ${CHAIN_JOB_STATUS}): submitted again after 120 s if a submit is left"
    sleep 120; continue ;;
  esac
  FAIL=1; result_line "$KEY: ended ${CHAIN_JOB_EXIT:-with no exit code} (status ${CHAIN_JOB_STATUS:-unknown}): chain stops, no retry"; break
done
[ $ok = 1 ] || [ $FAIL != 0 ] || FAIL=16  # 2 submits and the plan is still not all kept
result_line "chain ends, fault $FAIL: $(kept)"
exit $FAIL
