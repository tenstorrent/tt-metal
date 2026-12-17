#!/bin/bash
# Task 2037 chain on the project host: bash chain2037.sh <voice|text> [not before, epoch s]
# One job through the blx04 broker by blx04-submit.sh, ending by itself inside 600 s (job2037.sh). Sent again only after
# exit 7 (stopped on time: the driver goes on from its done files), at most 3 tries. Not before 19:45 PST 12-16: serving
# moves its trees 19:00-19:40 PST. The submit script keeps users first (health, live stream, sulphur's window, device-lint).
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
Q=/home/smarton/fasth3/data/t2037; D=/home/smarton/fasth3/tt-metal/tt-project/t2037; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=2037; CHAIN_LOG=$Q/chain.log
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=120
M=${1:-voice}; NB=${2:-0}
REASON="the Flash voice form's inputs, its ref2va weights and the text encoder are on the project host only; no weights are copied to the lane"
[ "$M" = voice ] || REASON="fallback: the lane cannot encode a new prompt; the text encoder is on the project host"
export FASTH3_BLX04_REASON="$REASON" FASTH3_BLX04_DUE=20:20 FASTH3_BLX04_TASK=2037
while [ "$(date +%s)" -lt "$NB" ]; do sleep 30; done
for t in 1 2 3; do
  CHAIN_STATE=$Q/$M.state
  printf '%s\n' "ID=audio-t2037-$M-$t" TASK=t2037 "CONFIG=audio-t2037-$M-$t" TIMEOUT=600 WORKDIR=$Q ENV=$D/env2037.yaml \
    "CMD=bash $D/job2037.sh 570 $M" "# blx04 reason: $REASON" "# blx04 due: 20:20" > $Q/job-$M-$t.spec
  chain_job $M.$t $D/blx04-submit.sh $Q/job-$M-$t.spec || true
  ok=${CHAIN_JOB_EXIT:-6}
  echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $M try $t: job ${CHAIN_JOB_ID:-none} exit $ok" | tee -a $Q/chain-steps.log
  $TTP progress report result --key "$M-$t" "$M job ${CHAIN_JOB_ID:-none} on blx04 rc $ok, $(ls $Q/out/$M/*/s*/done 2>/dev/null | wc -l) clips done" >/dev/null 2>&1 || true
  $TTP note "t2037: $M job ${CHAIN_JOB_ID:-none} on blx04 ended with rc $ok (try $t); files in $Q/out/$M"
  [ "$ok" = 7 ] && [ ! -e $Q/out/$M/done ] || break
done
exit 0
