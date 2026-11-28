#!/bin/bash
# t906 chain on blx04: one broker job (run906.sh: both clip lengths, one model load), resubmitted only after a
# preempt (users' jobs go first) or when it ran out of time with a length left (exit 7), at most 3 tries; any other
# end stops for a worker to read. It starts after t903's chain ends (this batch's order on the box: 908, 903, 906),
# or after 150 minutes. blx04-submit.sh refuses while a FastH3 job runs or waits there, and chain_job tries again.
# Relaunch unchanged after a reboot: chainlib adopts jobs already submitted.
# Launch: ttp detach chain906 --idle-ok "waits on the blx04 broker" -- bash <this file>
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t906; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain906
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=400; CHAIN_SUBMIT_WAIT=45; CHAIN_PLAN=1
ok=0
trap 'rc=$?; [ $rc = 0 ] && rc=$((1 - ok)); echo $rc > "$M"' EXIT
n=0; until [ -e $P/t903/chain903.done ] || [ $n -ge 150 ]; do n=$((n + 1)); sleep 60; done
spec=$D/spec.txt
printf 'ID=t906-setup\nTASK=t906\nCONFIG=t906-setup\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run906.sh\n' \
  $R $P/t636/env636.yaml $D > $spec
for t in 1 2 3; do
  [ -e $R/out/complete ] && { ok=1; break; }
  rc=0; chain_job setup.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
  echo "setup.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc done=$([ -e $R/out/complete ] && echo yes || echo no) box=blx04 $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
  [ -e $R/out/complete ] && { ok=1; break; }
  [ -n "$CHAIN_JOB_ID" ] || break
  if [ "${CHAIN_JOB_EXIT:--}" = 7 ]; then sleep 45
  elif [ "${CHAIN_JOB_EXIT:--}" = - ] && echo "$CHAIN_JOB_STATUS" | grep -qiE 'preempt|killed|cancel'; then sleep 120
  else break; fi
done
k=failure; [ $ok = 1 ] && k=result
ttp progress report $k --key t906-setup "ref2va set-up old against new: ok=$ok, last job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT" || true
echo "chain done ok=$ok $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
