#!/bin/bash
# Task 2091: one device job on blx04 through the broker (chain_job: a relaunch adopts the job).
# Usage: chain2091.sh <spec name> (job-<name>.spec in the kit; sent once, never repeated by the chain).
set -eo pipefail
D=/home/smarton/fasth3/data/t2091/kit
p=${1:?spec name}
source "${CHAINLIB:-/home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh}"
M=$D/chain2091-$p.done; rm -f "$M"
CHAIN_STATE=$D/chain2091.state; CHAIN_LOG=$D/chain2091.log
CHAIN_SSH=
# Task 2091 one job; promised time on blx04: 22:30 PST.
CT=2091; DUE=22:30
CHAIN_BOX=blx04 CHAIN_TASK=$CT CHAIN_SUBMIT_WAIT=90 CHAIN_SUBMIT_TRIES=60
export FASTH3_BLX04_REASON="task 2089's kit, the Flash weights, the voice files and job 502's clips for the frame check are on blx04; none of them may be copied to a borrowed box."
export FASTH3_BLX04_DUE=$DUE FASTH3_BLX04_TASK=$CT
SUB=$D/blx04-submit.sh
trap 'echo $? > "$M"' EXIT
[ -e $D/job-$p.spec ] || { echo "no spec job-$p.spec"; exit 2; }
CHAIN_JOB_EXIT=
chain_job $p $SUB $D/job-$p.spec || true
echo "$p exit ${CHAIN_JOB_EXIT:-none} $(TZ=America/Los_Angeles date +%H:%M) PST" >> $D/chain2091.phases
