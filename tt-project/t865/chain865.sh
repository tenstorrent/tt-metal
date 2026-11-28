#!/bin/bash
# t865 chain on blx04: broker jobs of run865.sh (spec.txt), one at a time, until every phase is done. A job is
# submitted again after exit 7 (it passed, phases remain: the next one skips what is done) or after a preempt (users'
# jobs go first there), at most 4 times in all; any other end stops the chain for a worker to read.
# Disk is checked by the submit script's lint. Relaunch unchanged after a reboot: chainlib adopts a job already submitted.
# Launch: ttp detach chain865 --idle-ok "waits on the blx04 broker" -- bash <this file>
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/chain865.done; rm -f "$M"
CHAIN_STATE=$D/chain865.state; CHAIN_LOG=$D/chain865.log; CHAIN_SSH=
CHAIN_SUBMIT_WAIT=60; CHAIN_SUBMIT_TRIES=240
trap 'echo $? > "$M"' EXIT
for t in 1 2 3 4; do
  if chain_job setup.$t $D/blx04-submit.sh $D/spec.txt; then exit 0; fi
  echo "[chain865] job ${CHAIN_JOB_ID:-none} status ${CHAIN_JOB_STATUS:-refused} exit ${CHAIN_JOB_EXIT:-none} (try $t)"
  # exit 7: phases remain. A preempt shows as status killed, exit -
  [ "${CHAIN_JOB_EXIT:-}" = 7 ] || { [ "${CHAIN_JOB_EXIT:--}" = - ] && echo "$CHAIN_JOB_STATUS" | grep -qiE 'preempt|killed|cancel'; } || break
  sleep 120
done
exit 1
