#!/bin/bash
# Task 1949 chain on the project host:
#   bash chain1949.sh <name> <label>:<plain arms or ->:<voice arms or ->:<tries>[:<voice file>[:<run1949.sh's 5th argument>]] ...
# A step is a label; it is sent again while its job ends with 7 (stopped or out of time), at most <tries> times (a
# timing step, plan=..., measures every arm again in a folder of the new job's own). Jobs go through the blx04 broker
# by blx04-submit.sh, one at a time, each ending by itself inside 600 s.
# Tasks 1946 and 1947 go first on blx04 (coordinator update 00:52 PST 12-16, order o954): before each submit this
# looks for a chain or job of theirs every 2 minutes, at most 45 minutes, then submits and says so in a note.
# The FIRST note goes out the moment the first job has its id; a note with the state goes out at 02:30 PST if no job
# has started by then (coordinator update 00:56 PST).
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
NAME=${1:?name}; shift
Q=/home/smarton/fasth3/data/t1949; D=$Q/job; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
M=$Q/$NAME.done; rm -f "$M"
CHAIN_STATE=$Q/$NAME.state; CHAIN_LOG=$Q/chain.log; CHAIN_SSH=
CHAIN_BOX=blx04; CHAIN_TASK=1949
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
REASON="the ErosMax weights, the trees and the job kits of tasks 1942 and 1946 are staged only on blx04; staging them on yyz2-c21u08 (about 54 G) would put /mnt/raid there under the owner's 200 G floor (message id 6345)"
R=0; trap 'echo $R > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
theirs() {  # a chain or a job of task 1946 or 1947 for blx04: waiting to submit, queued or running
  pgrep -af 'data/t194[67]/job/(chain|run)194[67]' | grep -v pgrep | grep -q . && return 0
  tt-device-mcp status 2>/dev/null | sed -n '/^RUNNING/,/^RECENT/p' | grep -qE 't194[67]'
}
gate() {
  local t0; t0=$(date +%s)
  while theirs; do
    if [ $(($(date +%s) - t0)) -ge 2700 ]; then
      $TTP note "t1949: held my blx04 job 45 minutes for the jobs of tasks 1946 and 1947 and one of theirs is still up: sending mine now, at $(now) (coordinator update 00:52 PST)"
      return 0
    fi
    echo "$(now) gate: a chain or job of task 1946 or 1947 is up, looking again in 2 min" >> $Q/chain-steps.log
    sleep 120
  done
}
first_note() {  # <chain key>: model-free, ends with the chain
  local key=$1 late=$(date -d '2026-12-16 10:30:00 UTC' +%s) said=0 id
  while kill -0 $$ 2>/dev/null; do
    id=$(awk -F'\t' -v k="$key" '$1 == k && $2 == "job" { print $3 }' "$CHAIN_STATE" 2>/dev/null | tail -n 1)
    if [ -n "$id" ]; then
      $TTP note "FIRST: t1949 job $id sent to the blx04 broker at $(now): the plain first + last twin, the voice form with the encoder split off and with it on, one pass 8 forwards, ErosMax fast 10 s 1344x768, a new voice per timed clip, seeds 42-44, all arms in this one job. Padding ladder, the same in every arm: serving's 2048-row ladder (a rung every 2048 rows up to 131072), which serving sets in h3_dense_ladder, ltx_server/worker.py:1210 of the serving project (H3_BUCKET_STEP = 2048), for every H3 pipeline its worker builds; my driver puts the same rungs on each process and logs the rows packed and padded per clip. No arm switches the sound trace off. Rows follow about 20 minutes after the job starts."
      return 0
    fi
    if [ $said = 0 ] && [ "$(date +%s)" -ge "$late" ]; then
      said=1
      $TTP note "t1949: my blx04 job has not started by 02:30 PST: it waits its turn at the blx04 broker (tasks 1946 and 1947 first, one FastH3 job at a time). New time for the rows: about 25 minutes after it is sent; the FIRST note names that minute."
    fi
    sleep 10
  done
}
n=0
for step in "$@"; do
  IFS=: read -r L PARMS VARMS TRIES VF MODE <<< "$step"
  ok=6
  for t in $(seq 1 "$TRIES"); do
    SPEC=$D/job-$L-$t.spec
    printf '%s\n' "ID=woman-t1949-$L-$t" TASK=t1949 "CONFIG=woman-t1949-$L-$t" TIMEOUT=600 WORKDIR=$Q ENV=$D/env1949.yaml \
      "CMD=bash $D/run1949.sh 570 $L $PARMS $VARMS ${MODE:--} $VF" "# blx04 reason: $REASON" > $SPEC
    n=$((n + 1)); [ $n = 1 ] && { first_note $L.$t & }
    gate
    chain_job $L.$t $D/blx04-submit.sh $SPEC || true
    echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $L try $t: job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}" | tee -a $Q/chain-steps.log
    ok=${CHAIN_JOB_EXIT:-6}
    [ "$ok" = 7 ] || break
  done
  [ "$ok" = 0 ] || { [ $R != 0 ] || R=$ok; echo "$L ended with $ok" | tee -a $Q/chain-steps.log; }
done
exit $R
