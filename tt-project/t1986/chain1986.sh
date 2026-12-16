#!/bin/bash
# Task 1986: the one blx04 broker job, through chain_job (the job id is kept in a state file). It sends no second job.
# Job S: ErosMax fast (3 small + 1 full as served), Momo scene, seed 42: task 1940's request with its sound kept.
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
Q=/home/smarton/fasth3/data/t1986; D=$Q/job; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=1986; CHAIN_LOG=$Q/chain.log
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
export FASTH3_BLX04_DUE=11:15 FASTH3_BLX04_TASK=1986
L=S; REASON="the served ErosMax fast files and the kit that keeps the raw sound are only on blx04 (task 1940 removed the file from yyz2-c21u08, no staging there again)"
export FASTH3_BLX04_REASON="$REASON"
SPEC=$D/job-$L-1.spec; CHAIN_STATE=$Q/$L.state
printf '%s\n' "ID=audio-t1986-$L-1" TASK=t1986 "CONFIG=audio-t1986-$L-1" TIMEOUT=300 WORKDIR=$Q ENV=$D/env1986.yaml \
  "CMD=bash $D/run1986.sh 270 $L v1t:p31:42" "# blx04 reason: $REASON" "# blx04 due: 11:15" > $SPEC
chain_job $L.1 $D/blx04-submit.sh $SPEC || true
ok=${CHAIN_JOB_EXIT:-6}
echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST $L try 1: job ${CHAIN_JOB_ID:-none} exit $ok" | tee -a $Q/chain-steps.log
$TTP note "t1986 blx04 job $L: broker job ${CHAIN_JOB_ID:-none} exit $ok ($(ls $Q/out/*/done-*.json 2>/dev/null | wc -l) clip saved)" >/dev/null 2>&1 || true
echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST chain end" | tee -a $Q/chain-steps.log
touch $Q/chain.done
