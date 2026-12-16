#!/bin/bash
# Task 1982 chain on the project host: bash chain1982.sh   (one job through the blx04 broker by t1982/blx04-submit.sh, ends by itself inside 600 s by task 1966's run1966d.sh).
# Job H: the served hybrid file, voice B + first + last, 4 forwards one pass, SHORT prompt, seeds 42 / 45 / 47 (the card's short clips are task 1966's job Q).
# Sent again only if it ended with 7 and saved no clip, at most 3 tries in all.
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
Q=/home/smarton/fasth3/data/t1966; D=$Q/job; K=/home/smarton/fasth3/tt-metal/tt-project/t1982; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=1982; CHAIN_LOG=$Q/chain1982.log
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
export FASTH3_BLX04_REASON="the served tree c43101b15110, the hybrid file and task 1966's kit and noise are staged on blx04; one job of about 4 minutes"
export FASTH3_BLX04_DUE=10:45 FASTH3_BLX04_TASK=1982
L=h
for t in 1 2 3; do
  SPEC=$K/job-$L-$t.spec; CHAIN_STATE=$Q/t1982-$L.state
  printf '%s\n' "ID=woman-t1982-$L-$t" TASK=t1982 "CONFIG=woman-t1982-$L-$t" TIMEOUT=600 WORKDIR=$Q ENV=$D/env1966.yaml \
    "CMD=bash $D/run1966d.sh 570 $L hybrid/voice/4/short:42:4,short:45:4,short:47:4/260" "# blx04 reason: $FASTH3_BLX04_REASON" > $SPEC
  chain_job $L.$t $K/blx04-submit.sh $SPEC || true
  echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $L try $t: job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}" | tee -a $Q/chain-steps1982.log
  ok=${CHAIN_JOB_EXIT:-6}
  $TTP note "t1982: job H (${CHAIN_JOB_ID:-none}) ended with rc $ok (try $t); the CPU reads follow."
  [ "$ok" = 7 ] && [ -z "$(ls $Q/out/$L/*/clip-*.mp4 2>/dev/null)" ] || break
done
exit 0
