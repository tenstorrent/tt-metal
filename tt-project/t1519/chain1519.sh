#!/bin/bash
# chain1519.sh: task 1519's device jobs on blx04, one after the other, through chain_job (the job id of each is kept
# in chain1519.state, so a relaunch adopts a job instead of submitting it again). At most 3 jobs in all (the spec's
# limit): spec-j1 (seed 44: key off, key on, key off, key off again), spec-j2 (seeds 42 and 43: key on and off),
# and one resume of whichever ended with exit 7 (its limit before its plan was kept; kept clips are skipped).
# Writes chain1519.results (one line per job) and, at its end, chain1519.done with the worst rc.
# Launch: ttp detach chain1519 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1519/chain1519.sh
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); N=chain1519
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=240; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=2
worst=0; jobs=0; again=
trap 'echo $worst > "$M"' EXIT
run() {  # run <step name> <spec>: one broker job; sets rc and ex
  rc=0; jobs=$((jobs + 1))
  chain_job $1 $D/blx04-submit.sh $D/$2 || rc=$?
  ex=${CHAIN_JOB_EXIT:-?}
  echo "$(date '+%F %T') $1 ($2): rc $rc job ${CHAIN_JOB_ID:-none} ${CHAIN_JOB_STATUS:-?} exit $ex" >> $D/$N.results
}
for j in 1 2; do
  run $N.j$j.1 spec-j$j.txt
  if [ "$ex" = 7 ] && [ -z "$again" ]; then again=$j; elif [ $rc != 0 ]; then worst=$rc; fi
done
if [ -n "$again" ] && [ $jobs -lt 3 ]; then
  run $N.j$again.2 spec-j$again.txt
  [ $rc = 0 ] || worst=$rc
fi
exit $worst
