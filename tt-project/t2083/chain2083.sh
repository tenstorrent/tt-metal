#!/bin/bash
# Task 2083: its device jobs on blx04, one at a time through the broker (chain_job: a relaunch adopts a job).
# Usage: chain2083.sh <phase>... (k; a phase may be named again: each naming sends its next spec, and is
# skipped once the phase ended with exit 0 or failed with an exit other than 7 = ran out of time, send again).
set -eo pipefail
D=/home/smarton/fasth3/data/t2083/kit
source "${CHAINLIB:-/home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh}"
M=$D/chain2083.done; rm -f "$M"
CHAIN_STATE=$D/chain2083.state; CHAIN_LOG=$D/chain2083.log
CHAIN_SSH=
CHAIN_BOX=blx04 CHAIN_TASK=2083 CHAIN_SUBMIT_WAIT=90 CHAIN_SUBMIT_TRIES=60
export FASTH3_BLX04_REASON="job 432's inputs and the Flash ref2va weights are on blx04 only; yyz2-c21u08 takes no weight copy from the project host"
export FASTH3_BLX04_DUE=19:00 FASTH3_BLX04_TASK=2083
SUB=$D/blx04-submit.sh
trap 'echo $? > "$M"' EXIT
declare -A N LAST
for p in "$@"; do
  [ -z "${LAST[$p]}" ] || [ "${LAST[$p]}" = 7 ] || continue
  t=$(( ${N[$p]:-0} + 1 )); N[$p]=$t
  [ -e $D/job-$p-$t.spec ] || continue
  CHAIN_JOB_EXIT=
  chain_job $p.$t $SUB $D/job-$p-$t.spec || true
  LAST[$p]=${CHAIN_JOB_EXIT:-none}
  echo "$p send $t exit ${LAST[$p]} $(date +%H:%M)" >> $D/chain2083.phases
done
