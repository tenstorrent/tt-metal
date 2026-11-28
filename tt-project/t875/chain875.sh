#!/bin/bash
# chain875.sh: t875's blx04 broker jobs, one at a time, each at most 600 s and preemptable (users and
# priority-1 tasks go first: a refused submit waits a minute and tries again). One set per model load
# (run875.sh): 10Eros-Max first (the 4-forward cell, then 8 forwards), then HyperFlow, standard H3, LightX2V.
# A job that ran out of time (exit 7) or was preempted is submitted again and resumes after the clips kept.
# A set that fails otherwise twice writes /home/smarton/fasth3/data/t875/fail-<set> and the chain goes on.
# Launch: ttp detach chain875 --idle-ok "waits on the blx04 broker" -- bash tt-project/t875/chain875.sh
# A relaunch adopts the recorded jobs (chain875.state). End marker: /home/smarton/fasth3/data/t875/chain.done.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t875
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
CHAIN_STATE=$D/chain875.state; CHAIN_LOG=$D/chain875.log; CHAIN_SSH=
CHAIN_SUBMIT_WAIT=60; CHAIN_SUBMIT_TRIES=240
rm -f $R/chain.done
trap 'echo $? > $R/chain.done' EXIT
failed=0
for s in ${SETS:-eros hyperflow base lx158 lx243}; do
  case $s in base) max=14;; *) max=7;; esac
  t=0; bad=0; ok=0
  while [ $t -lt $max ] && [ $bad -lt 2 ]; do
    t=$((t + 1))
    chain_job $s.$t $D/blx04-submit.sh $D/spec-$s.txt; rc=$?
    echo "$(date -u '+%F %T') $s.$t job ${CHAIN_JOB_ID:-none} status ${CHAIN_JOB_STATUS:-refused} exit ${CHAIN_JOB_EXIT:-none} rc $rc" >> $D/chain875.jobs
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
