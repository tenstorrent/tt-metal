#!/bin/bash
# Task 1946 chain on the project host: bash chain1946.sh <name> <label>:<plain arms or ->:<voice arms or ->:<tries> ...
# A step is a label folder; it is sent again (the driver goes on after its saved clips) while its job ends with 7
# (stopped or out of time), at most <tries> times. Jobs go through the blx04 broker by blx04-submit.sh, one at a
# time, each ending by itself inside 600 s.
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
NAME=${1:?name}; shift
Q=/home/smarton/fasth3/data/t1946; D=$Q/job
M=$Q/$NAME.done; rm -f "$M"
CHAIN_STATE=$Q/$NAME.state; CHAIN_LOG=$Q/chain.log; CHAIN_SSH=
CHAIN_BOX=blx04; CHAIN_TASK=1946
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
R=0; trap 'echo $R > "$M"' EXIT
for step in "$@"; do
  IFS=: read -r L PARMS VARMS TRIES VF <<< "$step"
  ok=6
  for t in $(seq 1 "$TRIES"); do
    SPEC=$D/job-$L-$t.spec
    printf '%s\n' "ID=momo-t1946-$L-$t" TASK=t1946 "CONFIG=momo-t1946-$L-$t" TIMEOUT=600 WORKDIR=$Q ENV=$D/env1946.yaml \
      "CMD=bash $D/run1946.sh 570 $L $PARMS $VARMS ${VF:+- $VF}" \
      "# blx04 reason: converted ErosMax leaf, task 1942's drivers, voice files and warm caches are on blx04 only; f302/f201 run another build with no ErosMax leaf; yyz2-c21u08 would need 2 device build jobs first (task 1946)" > $SPEC
    chain_job $L.$t $D/blx04-submit.sh $SPEC || true
    echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $L try $t: job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}" | tee -a $Q/chain-steps.log
    ok=${CHAIN_JOB_EXIT:-6}
    [ "$ok" = 7 ] || break
  done
  [ "$ok" = 0 ] || { [ $R != 0 ] || R=$ok; echo "$L ended with $ok" | tee -a $Q/chain-steps.log; }
done
exit $R
