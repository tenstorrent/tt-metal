#!/bin/bash
# Task 2003 chain on the project host: bash chain2003.sh voice   (forms in turn, each one job through the blx04 broker by blx04-submit.sh, ending by itself
# inside 600 s by job2003.sh). Sent again only after exit 7 (stopped on time, e.g. the ref2va DiT leaf still building), at most 3 tries.
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
Q=/home/smarton/fasth3/data/t2003; D=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t2003/tt-project/t2003; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=2003; CHAIN_LOG=$Q/chain.log
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
REASON="yyz2-c21u08's route is down (loopback forward refused) so the Flash text arms of task 2003 run here, one job at a time, after the voice job"
export FASTH3_BLX04_REASON="$REASON" FASTH3_BLX04_DUE=14:15 FASTH3_BLX04_TASK=2003
FORMS=${*:-card}
# the voice job goes first: wait for its end (done, or its chain gave up)
while [ ! -e $Q/out/voice/done ] && ! grep -q "voice try 3:" $Q/chain-steps.log 2>/dev/null; do
  grep -q "voice try [12]: job [0-9]* exit [016]" $Q/chain-steps.log 2>/dev/null && break
  sleep 20
done
for M in $FORMS; do
for t in 1 2; do
  SPEC=$D/job-$M-$t.spec; CHAIN_STATE=$Q/$M.state
  printf '%s\n' "ID=audio-t2003-$M-$t" TASK=t2003 "CONFIG=audio-t2003-$M-$t" TIMEOUT=600 WORKDIR=$Q ENV=$D/env2003.yaml \
    "CMD=bash $D/job2003.sh 570 $M" "# blx04 reason: $REASON" "# blx04 due: 14:15" > /tmp/job-$M-$t.spec
  cp /tmp/job-$M-$t.spec $Q/job-$M-$t.spec
  chain_job $M.$t $D/blx04-submit.sh $Q/job-$M-$t.spec || true
  ok=${CHAIN_JOB_EXIT:-6}
  echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $M try $t: job ${CHAIN_JOB_ID:-none} exit $ok" | tee -a $Q/chain-steps.log
  $TTP note "t2003: $M job ${CHAIN_JOB_ID:-none} ended with rc $ok (try $t); files in $Q/out/$M"
  [ "$ok" = 7 ] && [ ! -e $Q/out/$M/done ] || break
done
done
exit 0
