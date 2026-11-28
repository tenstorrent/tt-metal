#!/bin/bash
# chain884.sh: t884's blx04 broker jobs, one at a time, each at most 600 s and preemptable (users go first: a
# refused submit waits 30 s and tries again). One job per cell (run884.sh): 10Eros-Max 6 s, HyperFlow 6 s,
# HyperFlow 10 s. A job that ran out of time (exit 7) or was preempted is submitted again and resumes after
# the clips kept. A cell that fails otherwise twice writes /home/smarton/fasth3/data/t884/fail-<cell>.
# Launch: ttp detach chain884 --idle-ok "waits on the blx04 broker" -- bash tt-project/t884/chain884.sh
# A relaunch adopts the recorded jobs (chain884.state). End marker: /home/smarton/fasth3/data/t884/chain.done.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t884
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
CHAIN_STATE=$D/chain884.state; CHAIN_LOG=$D/chain884.log; CHAIN_SSH=
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=480
rm -f $R/chain.done
trap 'echo $? > $R/chain.done' EXIT
failed=0
for s in ${CELLS:-eros158 hyperflow158 hyperflow243}; do
  t=0; bad=0; ok=0
  while [ $t -lt 5 ] && [ $bad -lt 2 ]; do
    t=$((t + 1))
    # r2: new keys after the driver's import fix (jobs 913 and 924 died at collection)
    chain_job $s.r2.$t $D/blx04-submit.sh $D/spec-$s.txt; rc=$?
    echo "$(date -u '+%F %T') $s.$t job ${CHAIN_JOB_ID:-none} status ${CHAIN_JOB_STATUS:-refused} exit ${CHAIN_JOB_EXIT:-none} rc $rc" >> $D/chain884.jobs
    if [ $rc = 0 ]; then ok=1; break; fi
    [ $rc != 11 ] && [ $rc != 255 ] || { echo "$s.$t: no submit accepted (rc $rc)" > $R/fail-$s; exit 1; }
    if [ "${CHAIN_JOB_EXIT:--}" = 7 ]; then :
    elif [ "${CHAIN_JOB_EXIT:--}" = - ] && echo "$CHAIN_JOB_STATUS" | grep -qiE 'preempt|killed|cancel'; then sleep 120
    else bad=$((bad + 1)); fi
  done
  if [ $ok = 1 ]; then rm -f $R/fail-$s
  else
    echo "$s: job ${CHAIN_JOB_ID:-none} status ${CHAIN_JOB_STATUS:-refused} exit ${CHAIN_JOB_EXIT:-none} after $t tries" > $R/fail-$s
    failed=1
  fi
done
exit $failed
