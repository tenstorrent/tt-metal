#!/bin/bash
# t794 chain on blx04: one batched broker job (run794.sh) for spec-<arg>.txt (none: fix; `158`: the 6 s check). It is
# submitted again only after a preempt (users' jobs go
# first there), at most 3 times in all; any other end stops the chain for a worker to read. Disk is checked here,
# before the submit. Relaunch unchanged after a reboot: chainlib adopts a job already submitted.
# Launch: ttp detach chain794 --idle-ok "waits on the blx04 broker" -- bash <this file> [158]
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); S=${1:-fix}
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/chain794.done; rm -f "$M"
CHAIN_STATE=$D/chain794.state; CHAIN_LOG=$D/chain794.log; CHAIN_SSH=
CHAIN_SUBMIT_WAIT=60; CHAIN_SUBMIT_TRIES=240
trap 'echo $? > "$M"' EXIT
free=$(df --output=avail -BG /home | tail -1 | tr -dc 0-9)
[ "${free:-0}" -ge 300 ] || { echo "[chain794] /home ${free}G free, under 300 G: no submit" | tee -a $CHAIN_LOG; exit 5; }
for t in 1 2 3; do
  if chain_job $S.$t $D/blx04-submit.sh $D/spec-$S.txt; then
    ttp progress report result --key t794-$S "blx04 job $CHAIN_JOB_ID ended with exit 0" || true; exit 0
  fi
  ttp progress report failure --key t794-$S "blx04 job ${CHAIN_JOB_ID:-none} status ${CHAIN_JOB_STATUS:-refused} exit ${CHAIN_JOB_EXIT:-none} (try $t)" || true
  # a preempt shows as status killed, exit -; exit 7 (plan open, time used up) is not resubmitted: the job cap is 4
  [ "${CHAIN_JOB_EXIT:--}" = - ] && echo "$CHAIN_JOB_STATUS" | grep -qiE 'preempt|killed|cancel' || break
  sleep 120
done
exit 1
