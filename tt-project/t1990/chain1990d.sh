#!/bin/bash
# Task 1990: the one blx04 broker job, through chain_job (the job id is kept in a state file). It sends no second job.
# Job D: the default path of the landing head 5b222417095b (d) beside its off key (o), three recipes.
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
Q=/home/smarton/fasth3/data/t1990; D=$Q/job; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=1990; CHAIN_LOG=$Q/chain.log
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
export FASTH3_BLX04_DUE=12:25 FASTH3_BLX04_TASK=1990
L=D; REASON="the landing head default path (task 1990): the ErosMax files, task 1986 kit and the head tree are on blx04 only"
export FASTH3_BLX04_REASON="$REASON"
SPEC=$D/job-$L-1.spec; CHAIN_STATE=$Q/$L.state
printf '%s\n' "ID=audio-t1990-$L-1" TASK=t1990 "CONFIG=audio-t1990-$L-1" TIMEOUT=500 WORKDIR=$Q ENV=$D/env1990d.yaml \
  "CMD=bash $D/run1990d.sh 460 $L v1t:momo.fd.42,momo.fo.42,momo.wd.42,momo.wo.42,momo.pd.42,momo.po.42,hedge.fd.44" "# blx04 reason: $REASON" "# blx04 due: 12:25" > $SPEC
chain_job $L.1 $D/blx04-submit.sh $SPEC || true
ok=${CHAIN_JOB_EXIT:-6}
echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST $L try 1: job ${CHAIN_JOB_ID:-none} exit $ok" | tee -a $Q/chain-steps.log
$TTP note "t1990 blx04 job $L: broker job ${CHAIN_JOB_ID:-none} exit $ok ($(ls $Q/out/*/done-*.json 2>/dev/null | wc -l) clip saved)" >/dev/null 2>&1 || true
echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST chain end" | tee -a $Q/chain-steps.log
touch $Q/chain.done
