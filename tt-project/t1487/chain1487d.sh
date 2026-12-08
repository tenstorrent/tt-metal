#!/bin/bash
# chain1487d.sh [<name>]: the four device jobs of the head's on/off check, in order and one at a time, each one spec
# on the blx04 broker through blx04-submit.sh (600 s, preemptable):
#   j1 spec-j1.txt  ErosMax on the head (label v1tl): warm-up, arm 2p (trim on) and arm 2o (trim off) twice each, the
#                   fast stream recipe (arm 2e, first+last frame)
#   j2 spec-j2.txt  ErosMax on the base (label v1th): warm-up, arm 2p, arm 2e
#   j3 spec-j3.txt  the 8-step HyperFlow clip on the head (label hffml)
#   j4 spec-j4.txt  the same on the base (label hffmh)
# A job that fails does not stop the chain: the next spec still runs; every result is a line of <name>.results. A job
# that ends with part of its plan kept (exit 7: preempted, or out of budget) is followed once by the same spec (the
# run script skips the clips already kept). A refused submit (users first, a stream, a window of sulphur's) is tried
# again every 60 s. Resumable: launched again with the same name, every job already submitted is adopted, not sent
# twice (chainlib.sh, state in <name>.state).
# Launch: ttp detach <name> --idle-ok "waits on the blx04 broker" -- bash chain1487d.sh <name>
# Exit: 0 when all four jobs ended with exit 0, else the last failed job's chain_job code.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); N=${1:-dev}
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=240; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=4
worst=0
trap 'echo $worst > "$M"' EXIT
for j in j1 j2 j3 j4; do
  for t in 1 2; do
    rc=0; chain_job $N.$j.$t $D/blx04-submit.sh $D/spec-$j.txt || rc=$?
    echo "$(date '+%F %T') $N.$j.$t: rc $rc job ${CHAIN_JOB_ID:-none} ${CHAIN_JOB_STATUS:-?} exit ${CHAIN_JOB_EXIT:-?}" >> $D/$N.results
    [ "$CHAIN_JOB_EXIT" = 7 ] || break
  done
  [ $rc = 0 ] || worst=$rc
done
exit $worst
