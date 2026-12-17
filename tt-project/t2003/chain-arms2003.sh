#!/bin/bash
# Task 2003 chain on the project host: bash chain2003.sh voice   (forms in turn, each one job through the blx04 broker by blx04-submit.sh, ending by itself
# inside 600 s by job2003.sh). Sent again only after exit 7 (stopped on time, e.g. the ref2va DiT leaf still building), at most 3 tries.
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
Q=/home/smarton/fasth3/data/t2003; D=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t2003-notes/tt-project/t2003; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=2003; CHAIN_LOG=$Q/chain.log
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
REASON="task 2003 part C (order 6901, o1097): Flash audio limit before the clamp, voice form seeds 42-44 and text forms, raw waveform dump, same box, one job at a time"
export FASTH3_BLX04_REASON="$REASON" FASTH3_BLX04_DUE=19:30 FASTH3_BLX04_TASK=2003
FORMS=${*:-card}
for M in $FORMS; do
for t in 1 2; do
  SPEC=$D/job-$M-r$t.spec; CHAIN_STATE=$Q/$M.state
  printf '%s\n' "ID=audio-t2003-$M-r$t" TASK=t2003 "CONFIG=audio-t2003-$M-r$t" TIMEOUT=600 WORKDIR=$Q ENV=$D/env2003.yaml \
    "CMD=bash $D/job2003.sh 570 $M" "# blx04 reason: $REASON" "# blx04 due: 19:30" > /tmp/job-$M-r$t.spec
  cp /tmp/job-$M-r$t.spec $Q/job-$M-r$t.spec
  chain_job $M.$t $D/blx04-submit.sh $Q/job-$M-r$t.spec || true
  ok=${CHAIN_JOB_EXIT:-6}
  echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $M try $t: job ${CHAIN_JOB_ID:-none} exit $ok" | tee -a $Q/chain-steps.log
  $TTP note "t2003: $M job ${CHAIN_JOB_ID:-none} ended with rc $ok (try $t); files in $Q/out/$M"
  [ "$ok" = 7 ] && [ ! -e $Q/out/$M/done ] || break
done
done
exit 0
