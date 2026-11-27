#!/bin/bash
# t811 chain on blx04: one broker job (run811.sh, spec-e2e.txt). It is submitted again only after a preempt (users'
# jobs go first there), at most 3 times in all; any other end stops the chain for a worker to read. Disk is checked
# by the submit script's lint. Relaunch unchanged after a reboot: chainlib adopts a job already submitted.
# Launch: ttp detach chain811 --idle-ok "waits on the blx04 broker" -- bash <this file>
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/chain811.done; rm -f "$M"
CHAIN_STATE=$D/chain811.state; CHAIN_LOG=$D/chain811.log; CHAIN_SSH=
CHAIN_SUBMIT_WAIT=60; CHAIN_SUBMIT_TRIES=240
trap 'echo $? > "$M"' EXIT
for t in 1 2 3; do
  if chain_job e2eb.$t /home/smarton/fasth3/tt-metal/tt-project/t794/blx04-submit.sh $D/spec-e2e.txt; then
    ttp progress report result --key t811-e2e "blx04 job $CHAIN_JOB_ID ended with exit 0" || true; exit 0
  fi
  ttp progress report failure --key t811-e2e "blx04 job ${CHAIN_JOB_ID:-none} status ${CHAIN_JOB_STATUS:-refused} exit ${CHAIN_JOB_EXIT:-none} (try $t)" || true
  # a preempt shows as status killed, exit -
  [ "${CHAIN_JOB_EXIT:--}" = - ] && echo "$CHAIN_JOB_STATUS" | grep -qiE 'preempt|killed|cancel' || break
  sleep 120
done
exit 1
