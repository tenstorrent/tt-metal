#!/bin/bash
# t913 chain on blx04: one broker job for run913.sh <args>, resubmitted after a preempt (users' jobs go first) and,
# up to RETRY7 times, when it ran out of time with progress kept (exit 7). Any other end stops for a worker to read.
# blx04-submit.sh refuses while a FastH3 job runs or waits there, and chain_job tries again. Relaunch unchanged
# after a reboot: chainlib adopts jobs already submitted.
# Usage: chain913.sh <name> <retries on exit 7> <done marker> <run913.sh args...>
# Launch: ttp detach chain913-<name> --idle-ok "waits on the blx04 broker" -- bash <this file> <name> ...
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t913; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain913-${1:?name}; RETRY7=${2:?retries}; MARK=${3:?done marker}; shift 3
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=400; CHAIN_SUBMIT_WAIT=45; CHAIN_PLAN=2
FAIL=1
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
spec=$D/spec-$N.txt
printf 'ID=t913-%s\nTASK=t913\nCONFIG=t913-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run913.sh %s\n' \
  $N $N $R $P/t636/env636.yaml $D "$*" > $spec
sevens=0
for t in 1 2 3 4 5 6; do
  [ -e "$MARK" ] && break
  rc=0; chain_job $N.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
  echo "$N.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc done=$([ -e "$MARK" ] && echo yes || echo no) box=blx04 $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
  [ -e "$MARK" ] && break
  [ -n "$CHAIN_JOB_ID" ] || break
  if [ "${CHAIN_JOB_EXIT:--}" = 7 ]; then
    sevens=$((sevens + 1)); [ $sevens -le $RETRY7 ] || break; sleep 45
  elif [ "${CHAIN_JOB_EXIT:--}" = - ] && echo "$CHAIN_JOB_STATUS" | grep -qiE 'preempt|killed|cancel'; then sleep 120
  else break; fi
done
[ -e "$MARK" ] && FAIL=0
echo "chain done fail=$FAIL $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
