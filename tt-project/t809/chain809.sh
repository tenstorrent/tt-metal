#!/bin/bash
# t809 chain on the blx04 broker: smoke, then the A/B jobs; at most 4 jobs that ran (exit 0 or 7).
# A job the broker preempted or killed is submitted again; any other failure stops the chain for a look.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t809
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
CHAIN_STATE=$D/chain809.state; CHAIN_LOG=$D/chain809.log; CHAIN_SSH=
CHAIN_SUBMIT_WAIT=20; CHAIN_SUBMIT_TRIES=720
rm -f $R/chain.done
trap 'echo $? > $R/chain.done' EXIT
mark() {
  case $1 in
    smoke) echo $R/out/smoke/done ;;
    f243) echo $R/out/f243/done ;;
    f158) echo $R/out/f158/done-extras ;;
    f243x) echo $R/out/f243/done-extras ;;
  esac
}
ran=${RAN:-0}; pre=0; failed=0
for s in ${SETS:-smoke f243 f158 f243x}; do
  t=0
  while [ ! -e "$(mark $s)" ]; do
    [ $ran -lt 4 ] || { echo "$s: left out, 4 jobs ran" > $R/fail-$s; failed=1; break; }
    t=$((t + 1))
    chain_job $s.$t $D/blx04-submit.sh $D/spec-$s.txt; rc=$?
    echo "$(date -u '+%F %T') $s.$t job ${CHAIN_JOB_ID:-none} status ${CHAIN_JOB_STATUS:-refused} exit ${CHAIN_JOB_EXIT:-none} rc $rc" >> $D/chain809.jobs
    [ $rc != 11 ] && [ $rc != 255 ] || { echo "$s.$t: no submit accepted (rc $rc)" > $R/fail-$s; exit 1; }
    if [ $rc = 0 ] || [ "${CHAIN_JOB_EXIT:--}" = 7 ]; then ran=$((ran + 1)); continue; fi
    if [ "${CHAIN_JOB_EXIT:--}" = - ] && echo "$CHAIN_JOB_STATUS" | grep -qiE 'preempt|killed|cancel' && [ $pre -lt 4 ]; then
      pre=$((pre + 1)); sleep 120; continue
    fi
    echo "$s.$t: job ${CHAIN_JOB_ID:-none} status ${CHAIN_JOB_STATUS:-none} exit ${CHAIN_JOB_EXIT:-none}" > $R/fail-$s; exit 1
  done
  [ ! -e "$(mark $s)" ] || rm -f $R/fail-$s
done
exit $failed
