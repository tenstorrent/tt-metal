#!/bin/bash
# t1071 chain: the two blx04 jobs of run1071.sh on a851b7656b8b, one after the other (blx04-submit.sh refuses a
# second t1071 job while one is queued; chain_job retries the submit every minute), then the host-side table.
#   before: a first-seen size rung, then a first-seen prompt bucket, with no warm clip for them
#   after:  the same requests after one extra warm clip (it also runs when `before` failed: its rows stand alone)
# A job that ran out of time or was preempted (exit 7) is submitted once more; it starts over.
# Rerunning the chain after a reboot resumes: recorded jobs are adopted, not resubmitted.
# Launch: ttp detach chain1071 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1071/chain1071.sh
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd)
source "${CHAINLIB:-/home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh}"
M=$D/chain1071.done; rm -f "$M"
CHAIN_STATE=$D/chain1071.state; CHAIN_LOG=$D/chain1071.log; CHAIN_SSH=; CHAIN_PLAN=4
CHAIN_SUBMIT_TRIES=45; CHAIN_SUBMIT_WAIT=60
trap 'echo $? > "$M"' EXIT
rc=0
for arm in before after; do
  for try in 1 2; do
    chain_job $arm.$try $D/blx04-submit.sh "$D/spec-$arm.txt"; got=$?
    echo "[chain1071] $arm.$try job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$got"
    [ "$CHAIN_JOB_EXIT" = 7 ] || break
  done
  [ "$got" = 0 ] || rc=1
done
/home/smarton/fasth3/tt-metal/python_env/bin/python -I $D/measure1071.py > $D/chain1071.table.txt 2>&1 || rc=1
tail -30 $D/chain1071.table.txt
exit $rc
