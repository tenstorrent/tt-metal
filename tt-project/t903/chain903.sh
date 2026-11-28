#!/bin/bash
# t903 chain on blx04: one broker job per clip length (run903.sh 6, then 10), resubmitted only after a preempt
# (users' jobs go first) or when it ran out of time with progress kept (exit 7), at most 3 tries a length; any other
# end stops that length for a worker to read. It starts after t908's chain ends (the user's order for tonight goes
# first on the box), or after 90 minutes. blx04-submit.sh refuses while a FastH3 job runs or waits there, and
# chain_job tries again. Relaunch unchanged after a reboot: chainlib adopts jobs already submitted.
# Launch: ttp detach chain903 --idle-ok "waits on the blx04 broker" -- bash <this file>
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t903; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain903
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=400; CHAIN_SUBMIT_WAIT=45; CHAIN_PLAN=2
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
n=0; until [ -e $P/t908/chain908.done ] || [ $n -ge 90 ]; do n=$((n + 1)); sleep 60; done
for sec in 6 10; do
  spec=$D/spec-$sec.txt; ok=0
  printf 'ID=t903-len%s\nTASK=t903\nCONFIG=t903-len%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run903.sh %s\n' \
    $sec $sec $R $P/t636/env636.yaml $D $sec > $spec
  for t in 1 2 3; do
    [ -e $R/out/len$sec/done ] && { ok=1; break; }
    rc=0; chain_job len$sec.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
    echo "len$sec.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc done=$([ -e $R/out/len$sec/done ] && echo yes || echo no) box=blx04 $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
    [ -e $R/out/len$sec/done ] && { ok=1; break; }
    [ -n "$CHAIN_JOB_ID" ] || break
    if [ "${CHAIN_JOB_EXIT:--}" = 7 ]; then sleep 45
    elif [ "${CHAIN_JOB_EXIT:--}" = - ] && echo "$CHAIN_JOB_STATUS" | grep -qiE 'preempt|killed|cancel'; then sleep 120
    else break; fi
  done
  k=failure; [ $ok = 1 ] && k=result
  ttp progress report $k --key t903-len$sec "len$sec ok=$ok, last job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT" || true
  [ $ok = 1 ] || { FAIL=$((FAIL + 1)); echo "len$sec failed" >> $D/$N.results; }
done
echo "chain done fail=$FAIL $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
