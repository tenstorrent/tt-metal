#!/bin/bash
# Task 2082: one device job on blx04 through the broker (chain_job: a relaunch adopts the job).
# Usage: chain2082.sh <spec name> (job-<name>.spec in the kit; sent once, never repeated by the chain).
set -eo pipefail
D=/home/smarton/fasth3/data/t2082/kit
p=${1:?spec name}
source "${CHAINLIB:-/home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh}"
M=$D/chain2082-$p.done; rm -f "$M"
CHAIN_STATE=$D/chain2082.state; CHAIN_LOG=$D/chain2082.log
CHAIN_SSH=
# Task and promised time by spec name: task 2082 for its own jobs; s3 is task 2087 (due 19:00), s4 task 2088 (due 20:45).
case $p in s3) CT=2087; DUE=19:00 ;; s4) CT=2088; DUE=20:45 ;; *) CT=2082; DUE=18:15 ;; esac
CHAIN_BOX=blx04 CHAIN_TASK=$CT CHAIN_SUBMIT_WAIT=90 CHAIN_SUBMIT_TRIES=60
export FASTH3_BLX04_REASON="the HyperFlow 8 and Flash ref2va weights, job 432's inputs and task 2073's reader are on blx04 only; yyz2-c21u08 holds only Flash fl2va weights and takes no weight copy from the project host"
export FASTH3_BLX04_DUE=$DUE FASTH3_BLX04_TASK=$CT
SUB=$D/blx04-submit.sh
trap 'echo $? > "$M"' EXIT
[ -e $D/job-$p.spec ] || { echo "no spec job-$p.spec"; exit 2; }
CHAIN_JOB_EXIT=
chain_job $p $SUB $D/job-$p.spec || true
echo "$p exit ${CHAIN_JOB_EXIT:-none} $(TZ=America/Los_Angeles date +%H:%M) PST" >> $D/chain2082.phases
