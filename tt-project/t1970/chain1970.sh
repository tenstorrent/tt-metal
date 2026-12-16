#!/bin/bash
# Task 1970 chain on the project host: bash chain1970.sh <name> <label>:<tries> ...
# A step is one A/B job (run1970.sh, both arms in the job); it is sent again, into a label folder of its own
# (<label>-<try>), while its job ends with 7 (stopped for a user's job or out of time), at most <tries> times.
# Jobs go through the blx04 broker by blx04-submit.sh, one at a time, each ending by itself inside 600 s.
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
NAME=${1:?name}; shift
Q=/home/smarton/fasth3/data/t1970; D=$Q/job
M=$Q/$NAME.done; rm -f "$M"
CHAIN_STATE=$Q/$NAME.state; CHAIN_LOG=$Q/chain.log; CHAIN_SSH=
CHAIN_BOX=blx04; CHAIN_TASK=1970
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
R=0; trap 'echo $R > "$M"' EXIT
for step in "$@"; do
  IFS=: read -r L TRIES <<< "$step"
  ok=6
  for t in $(seq 1 "$TRIES"); do
    SPEC=$D/job-$L-$t.spec
    printf '%s\n' "ID=erosmax-t1970-$L-$t" TASK=t1970 "CONFIG=erosmax-t1970-$L-$t" TIMEOUT=600 WORKDIR=$Q ENV=$D/env1970.yaml \
      "CMD=bash $D/run1970.sh 570 $L-$t" \
      "# blx04 reason: task 1965's staged kit, ErosMax weights and caches are on blx04; another box would need a 40 GB copy for one short job" > $SPEC
    chain_job $L.$t $D/blx04-submit.sh $SPEC || true
    echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $L try $t: job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}" | tee -a $Q/chain-steps.log
    ok=${CHAIN_JOB_EXIT:-6}
    [ "$ok" = 7 ] || break
  done
  [ "$ok" = 0 ] || { [ $R != 0 ] || R=$ok; echo "$L ended with $ok" | tee -a $Q/chain-steps.log; }
done
exit $R
