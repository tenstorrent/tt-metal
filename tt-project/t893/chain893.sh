#!/bin/bash
# chain893.sh: t893's blx04 broker jobs, one at a time, each at most 600 s and preemptable (users and
# priority-1 tasks go first: a refused submit waits a minute and tries again). One set per model load
# (run893.sh): s158 (6 s: text and image jobs with Sol, image job dense), s243 (10 s: text and image jobs with Sol),
# d243 (10 s image job dense), t243 (10 s text job dense; skipped when #875's clips of the same settings are on disk).
# A job that ran out of time (exit 7) or was preempted is submitted again and resumes after the clips kept.
# A set that fails otherwise twice writes /home/smarton/fasth3/data/t893/fail-<set> and the chain goes on.
# Launch: ttp detach chain893 --idle-ok "waits on the blx04 broker" -- bash tt-project/t893/chain893.sh
# A relaunch adopts the recorded jobs (chain893.state). End marker: /home/smarton/fasth3/data/t893/chain.done.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t893
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
CHAIN_STATE=$D/chain893.state; CHAIN_LOG=$D/chain893.log; CHAIN_SSH=
CHAIN_SUBMIT_WAIT=20; CHAIN_SUBMIT_TRIES=720  # urgent task: a short retry, so the queue is not lost to the other chains
rm -f $R/chain.done
trap 'echo $? > $R/chain.done' EXIT
failed=0
have875() {  # #875's dense 10 s text clips at 8 and 4 forwards, seeds 0-4 (same tree, model file and settings)
  local a s; for a in 8 4; do for s in 0 1 2 3 4; do
    [ -s /home/smarton/fasth3/data/t875/out/eros243f$a/f${a}_k0_s$s.mp4 ] || return 1; done; done
}
for s in ${SETS:-s158 s243 d243 t243}; do
  max=5
  if [ $s = t243 ] && have875; then echo "$(date -u '+%F %T') t243 skipped: #875's clips are on disk" >> $D/chain893.jobs; continue; fi
  t=0; bad=0; ok=0
  while [ $t -lt $max ] && [ $bad -lt 2 ]; do
    t=$((t + 1))
    chain_job $s.$t $D/blx04-submit.sh $D/spec-$s.txt; rc=$?
    echo "$(date -u '+%F %T') $s.$t job ${CHAIN_JOB_ID:-none} status ${CHAIN_JOB_STATUS:-refused} exit ${CHAIN_JOB_EXIT:-none} rc $rc" >> $D/chain893.jobs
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
