#!/bin/bash
# Task 1972 chain on the project host: bash chain1972.sh <name> <label>:<tries> ...
# A step is one A/B job (run1972.sh, both arms in the job); it is sent again, into a label folder of its own
# (<label>-<try>), while its job ends with 7 (stopped for a user's job or out of time), at most <tries> times.
# Jobs go through the blx04 broker by blx04-submit.sh, one at a time, each ending by itself inside 590 s (task 1965's A/B took 250 s; the neighbouring clip and the base tree's process add about 150 s).
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
NAME=${1:?name}; shift
Q=/home/smarton/fasth3/data/t1972; D=$Q/job
M=$Q/$NAME.done; rm -f "$M"
CHAIN_STATE=$Q/$NAME.state; CHAIN_LOG=$Q/chain.log; CHAIN_SSH=
CHAIN_BOX=blx04; CHAIN_TASK=1972
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
R=0; trap 'echo $R > "$M"' EXIT
for step in "$@"; do
  IFS=: read -r L TRIES <<< "$step"
  ok=6
  for t in $(seq 1 "$TRIES"); do
    SPEC=$D/job-$L-$t.spec
    printf '%s\n' "ID=erosmax-t1972-$L-$t" TASK=t1972 "CONFIG=erosmax-t1972-$L-$t" TIMEOUT=590 WORKDIR=$Q ENV=$D/env1972.yaml \
      "CMD=bash $D/run1972.sh 560 $L-$t" \
      "# blx04 reason: task 1965's staged tree, kit, ErosMax weights and the clips to compare byte for byte are on blx04; another box would need a 40 GB copy for one 5-minute job." > $SPEC
    chain_job $L.$t $D/blx04-submit.sh $SPEC || true
    echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $L try $t: job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}" | tee -a $Q/chain-steps.log
    ok=${CHAIN_JOB_EXIT:-6}
    [ "$ok" = 7 ] || break
  done
  [ "$ok" = 0 ] || { [ $R != 0 ] || R=$ok; echo "$L ended with $ok" | tee -a $Q/chain-steps.log; }
done
exit $R
