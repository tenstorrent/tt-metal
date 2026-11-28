#!/bin/bash
# t897 chain on blx04: one broker job (run897.sh, spec-e2e.txt). It is submitted again only after a preempt (users'
# jobs go first there) or, once only, when it ran out of time with caches kept (exit 7: the wrapper's kill leaves the
# chips at the busy clock and the broker resets the box, so no second one unread); at most 4 times in all; any other
# end stops the chain for a worker to read. Steps are named e2e2.N: decode.N in the state file is job 925's round. Disk is checked by the submit script's lint. Relaunch unchanged after a
# reboot: chainlib adopts a job already submitted.
# Launch: ttp detach chain897 --idle-ok "waits on the blx04 broker" -- bash <this file>
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/chain897.done; rm -f "$M"
CHAIN_STATE=$D/chain897.state; CHAIN_LOG=$D/chain897.log; CHAIN_SSH=
CHAIN_SUBMIT_WAIT=60; CHAIN_SUBMIT_TRIES=240
# the end, pass or not: finish897.sh reads the rows, writes RESULT.md and tells the project
trap 'rc=$?; echo $rc > "$M"; bash $D/finish897.sh || rc=1; exit $rc' EXIT
sevens=0
for t in 1 2 3 4; do
  if chain_job ${STEP:-e2e2}.$t /home/smarton/fasth3/tt-metal/tt-project/t864/blx04-submit.sh $D/spec-e2e.txt; then
    echo "PASS job $CHAIN_JOB_ID" > $D/decode.verdict; exit 0
  fi
  echo "FAIL job ${CHAIN_JOB_ID:-none} status ${CHAIN_JOB_STATUS:-refused} exit ${CHAIN_JOB_EXIT:-none} (try $t)" > $D/decode.verdict
  # a preempt shows as status killed, exit -
  if [ "${CHAIN_JOB_EXIT:--}" = 7 ] && [ $((sevens++)) = 0 ]; then :
  elif [ "${CHAIN_JOB_EXIT:--}" = - ] && echo "$CHAIN_JOB_STATUS" | grep -qiE 'preempt|killed|cancel'; then sleep 120
  else break; fi
done
exit 1
