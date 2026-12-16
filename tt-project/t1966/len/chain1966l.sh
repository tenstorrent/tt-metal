#!/bin/bash
# Task 1966l chain on the project host: bash chain1966l.sh <label> <cells> <tries>
# The one job of the task, through the blx04 broker by blx04-submit.sh, ending by itself inside 600 s. It is sent
# again only if it ended with 7 (a broker stop or a preemption) and saved no clip, at most <tries> times in all.
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
L=${1:?label}; CELLS=${2:?cells}; TRIES=${3:?tries}
Q=/home/smarton/fasth3/data/t1966l; D=$Q/job; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
M=$Q/$L.done; rm -f "$M"
CHAIN_STATE=$Q/$L.state; CHAIN_LOG=$Q/chain.log; CHAIN_SSH=
CHAIN_BOX=blx04; CHAIN_TASK=1966l
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
REASON="ErosMax weights are staged only on blx04 since the staging on yyz2-c21u08 was removed (message id 6511)"
R=0; trap 'echo $R > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
nclips() { local n; n=$(grep -c '"kind": "clip"' $Q/out/$L/voice8/rows.jsonl 2>/dev/null); echo ${n:-0}; }
sent_note() {  # <chain key>: model-free, ends with the chain
  local key=$1 id
  while kill -0 $$ 2>/dev/null; do
    id=$(awk -F'\t' -v k="$key" '$1 == k && $2 == "job" { print $3 }' "$CHAIN_STATE" 2>/dev/null | tail -n 1)
    if [ -n "$id" ]; then
      $TTP note "t1966: length job $id sent to the blx04 broker at $(now) (try ${key##*.}): ErosMax fast one pass, voice B + first + last, seeds 43, 46, 44 x the long prompt cut after 5, 10 and 15 added sentences and the short prompt with neutral filler, 8 forwards; one process, at most 600 s. Rows follow about 15 minutes after it starts."
      $TTP obligation progress o954 "task 1966l: blx04 broker job $id sent $(now), prompt length against the sound sentences on seeds 43, 46, 44; rows in $Q/out/$L" > /dev/null 2>&1 || true
      return 0
    fi
    sleep 10
  done
}
ok=6
for t in $(seq 1 "$TRIES"); do
  SPEC=$D/job-$L-$t.spec
  printf '%s\n' "ID=woman-t1966-$L-$t" TASK=t1966 "CONFIG=woman-t1966-$L-$t" TIMEOUT=600 WORKDIR=$Q ENV=$D/env1966l.yaml \
    "CMD=bash $D/run1966l.sh 570 $L $CELLS" "# blx04 reason: $REASON" > $SPEC
  sent_note $L.$t &
  chain_job $L.$t $D/blx04-submit.sh $SPEC || true
  echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $L try $t: job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}" | tee -a $Q/chain-steps.log
  ok=${CHAIN_JOB_EXIT:-6}
  $TTP note "t1966: length job ${CHAIN_JOB_ID:-none} ended at $(now) with rc $ok (try $t): $(nclips) clips saved of $(echo "$CELLS" | tr ',' '\n' | grep -c .); the measure on yyz2-c31u02 follows."
  # the task's stop condition: a second job only if this one ended without clips (a broker stop or a preemption)
  { [ "$ok" = 7 ] && [ "$(nclips)" = 0 ]; } || break
done
R=$ok
exit $R
