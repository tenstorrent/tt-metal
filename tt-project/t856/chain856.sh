#!/bin/bash
# t856 chain on blx04: one broker job (run856.sh, spec-e2e.txt). It is submitted again only after a preempt (users'
# jobs go first there), at most 3 times in all; any other end stops the chain for a worker to read. It writes
# e2e.verdict for push856.sh: "PASS <head> job <id> ..." only when the job ended with exit 0 (passed, the tip's bytes).
# Disk is checked by the submit script's lint. Relaunch unchanged after a reboot: chainlib adopts a job already submitted.
# Launch: ttp detach chain856 --idle-ok "waits on the blx04 broker" -- bash <this file>
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp; HEAD_SHA=3f6678aa7edfa52e92c6cf85cb1bfc0150b96b29
M=$D/chain856.done; rm -f "$M"
CHAIN_STATE=$D/chain856.state; CHAIN_LOG=$D/chain856.log; CHAIN_SSH=
CHAIN_SUBMIT_WAIT=60; CHAIN_SUBMIT_TRIES=240
trap 'echo $? > "$M"' EXIT
for t in 1 2 3; do
  if chain_job e2e.$t $D/blx04-submit.sh $D/spec-e2e.txt; then
    echo "PASS $HEAD_SHA job $CHAIN_JOB_ID same_bytes_as_tip=yes" > $D/e2e.verdict
    $TTP progress report result --key t856-e2e "blx04 job $CHAIN_JOB_ID ended with exit 0" || true; exit 0
  fi
  why="blx04 job ${CHAIN_JOB_ID:-none} status ${CHAIN_JOB_STATUS:-refused} exit ${CHAIN_JOB_EXIT:-none} (try $t)"
  echo "FAIL $HEAD_SHA $why" > $D/e2e.verdict
  $TTP progress report failure --key t856-e2e "$why" || true
  # a preempt shows as status killed, exit -
  [ "${CHAIN_JOB_EXIT:--}" = - ] && echo "$CHAIN_JOB_STATUS" | grep -qiE 'preempt|killed|cancel' || break
  sleep 120
done
exit 1
