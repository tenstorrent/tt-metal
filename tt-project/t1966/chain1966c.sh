#!/bin/bash
# Task 1966 chain on the project host: bash chain1966c.sh   (job Q, then job R, each through the blx04 broker by
# blx04-submit.sh, each ending by itself inside 600 s by run1966b.sh). A job is sent again only if it ended with 7 and
# saved no clip, at most 3 tries in all; a failed or stopped job never blocks the next one.
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
Q=/home/smarton/fasth3/data/t1966; D=$Q/job; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=1966; CHAIN_LOG=$Q/chain.log
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
REASON="the card's ref2va file (41.5 GB) and its DiT cache are on blx04 only (task 1952's data folder) and the hybrid rows it stands beside were rendered there; FastH3's ErosMax staging on yyz2-c21u08 was removed on 12-16 and none goes there again without a new order (message id 6345)"
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
nclips() { cat $Q/out/$1/*/rows.jsonl 2>/dev/null | grep -c '"kind": "clip"'; }
sent_note() {  # <label> <chain key> <what>: model-free, ends with the chain
  local key=$2 id
  while kill -0 $$ 2>/dev/null; do
    id=$(awk -F'\t' -v k="$key" '$1 == k && $2 == "job" { print $3 }' "$Q/$1.state" 2>/dev/null | tail -n 1)
    if [ -n "$id" ]; then
      $TTP note "t1966: job $1 ($3) is $id at the blx04 broker since $(now) (try ${key##*.}); one job, at most 600 s; rows follow about 15 minutes after it starts."
      $TTP obligation progress o954 "task 1966: blx04 broker job $id sent $(now): $3; clips in $Q/out/$1" > /dev/null 2>&1 || true
      return 0
    fi
    sleep 10
  done
}
send() {  # <label> <what> <stage>...
  local L=$1 W=$2 ok=6 t; shift 2
  for t in 1 2 3; do
    local SPEC=$D/job-$L-$t.spec; CHAIN_STATE=$Q/$L.state
    printf '%s\n' "ID=woman-t1966-$L-$t" TASK=t1966 "CONFIG=woman-t1966-$L-$t" TIMEOUT=600 WORKDIR=$Q ENV=$D/env1966.yaml \
      "CMD=bash $D/run1966b.sh 570 $L $*" "# blx04 reason: $REASON" > $SPEC
    sent_note $L $L.$t "$W" &
    chain_job $L.$t $D/blx04-submit.sh $SPEC || true
    echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $L try $t: job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}" | tee -a $Q/chain-steps.log
    ok=${CHAIN_JOB_EXIT:-6}
    $TTP note "t1966: job $L (${CHAIN_JOB_ID:-none}) ended at $(now) with rc $ok (try $t): $(nclips $L) clips saved; the measure on yyz2-c31u02 follows."
    { [ "$ok" = 7 ] && [ "$(nclips $L)" = 0 ]; } || break
  done
  return $ok
}
send q "Q: seeds 42, 45, 47 at 4 forwards one pass: plain first + last (card file, hybrid) and voice B + first + last, both prompts, on the card file" \
  card/plain/4/42,45,47/160 hybrid/plain/4/42,45,47/160 card/voice/4/long:42:4,short:42:4,long:45:4,short:45:4,long:47:4,short:47:4/220
send r "R: served 3 small + 1 full Euler (quality fast), plain first + last, seeds 46, 43, card file then hybrid; then the hybrid's voice twins (long prompt, seeds 42, 45, 47)" \
  card/plain/31/46,43/150 hybrid/plain/31/46,43/150 hybrid/voice/4/long:42:4,long:45:4,long:47:4/200
exit 0
