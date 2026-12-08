#!/bin/bash
# chain1487q.sh [<name>]: the off arm of the second commit again (form p0c, spec-p2.txt: label v1tp on the commit of
# P0C.sha; arm po = arm 2p with MINIMAX_H3_CHROMA_PICTURE_REF=0, three renders: job 055 rendered a bicubic arm under the
# name 2q), on the blx04 broker through blx04-submit.sh (600 s, preemptable). It first waits for chain dev1487 to end
# (dev1487.done beside this script), so that at most one job of this task is in blx04's line. A job that ends with
# part of its plan kept (exit 7) is followed once by the same spec. A refused submit is tried again every 60 s.
# Resumable as chain1487d.sh is (chainlib.sh, state in <name>.state).
# Launch: ttp detach <name> --idle-ok "waits on the blx04 broker" -- bash chain1487q.sh <name>
# Exit: 0 when the job ended with exit 0, else its chain_job code.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); N=${1:-p0d1487}
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=240; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1
worst=0
trap 'echo $worst > "$M"' EXIT
while [ ! -e "$D/p0c1487.done" ]; do sleep 30; done
for t in 1 2; do
  rc=0; chain_job $N.p2.$t $D/blx04-submit.sh $D/spec-p2.txt || rc=$?
  echo "$(date '+%F %T') $N.p2.$t: rc $rc job ${CHAIN_JOB_ID:-none} ${CHAIN_JOB_STATUS:-?} exit ${CHAIN_JOB_EXIT:-?}" >> $D/$N.results
  [ "$CHAIN_JOB_EXIT" = 7 ] || break
done
[ $rc = 0 ] || worst=$rc
exit $worst
