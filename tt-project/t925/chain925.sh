#!/bin/bash
# chain925.sh: t925's blx04 broker jobs, one at a time, each at most 600 s and preemptable (users and
# priority-1 tasks go first: a refused submit waits a minute and tries again). One set per model load
# (run925.sh); SETS names them (default: time). At most MAX jobs a set (default 2).
# A job that ran out of time (exit 7) or was preempted is submitted again and resumes after the clips kept.
# A set that fails otherwise writes /home/smarton/fasth3/data/t925/fail-<set>.
# Launch: ttp detach chain925 --idle-ok "waits on the blx04 broker" -- bash tt-project/t925/chain925.sh
# A relaunch adopts the recorded jobs (chain925.state). End marker: /home/smarton/fasth3/data/t925/chain.done.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t925
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
CHAIN_STATE=$D/chain925.state; CHAIN_LOG=$D/chain925.log; CHAIN_SSH=
CHAIN_SUBMIT_WAIT=60; CHAIN_SUBMIT_TRIES=240
rm -f $R/chain.done
trap 'echo $? > $R/chain.done' EXIT
failed=0
for s in ${SETS:-time}; do
  max=${MAX:-2}; t=0; ok=0
  while [ $t -lt $max ]; do
    t=$((t + 1))
    chain_job $s.$t $D/blx04-submit.sh $D/spec-$s.txt; rc=$?
    echo "$(date -u '+%F %T') $s.$t job ${CHAIN_JOB_ID:-none} status ${CHAIN_JOB_STATUS:-refused} exit ${CHAIN_JOB_EXIT:-none} rc $rc" >> $D/chain925.jobs
    if [ $rc = 0 ]; then ok=1; break; fi
    [ $rc != 11 ] && [ $rc != 255 ] || { echo "$s.$t: no submit accepted (rc $rc)" > $R/fail-$s; exit 1; }
    if [ "${CHAIN_JOB_EXIT:--}" = 7 ]; then :
    elif [ "${CHAIN_JOB_EXIT:--}" = - ] && echo "$CHAIN_JOB_STATUS" | grep -qiE 'preempt|killed|cancel'; then sleep 120
    else break; fi
  done
  if [ $ok = 1 ]; then rm -f $R/fail-$s
  else
    echo "$s: job ${CHAIN_JOB_ID:-none} status ${CHAIN_JOB_STATUS:-refused} exit ${CHAIN_JOB_EXIT:-none} after $t tries" > $R/fail-$s
    failed=1
  fi
done
exit $failed
