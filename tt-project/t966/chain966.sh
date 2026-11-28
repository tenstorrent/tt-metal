#!/bin/bash
# t966 chain on blx04 (from t906/chain906.sh): one broker job (run966.sh <sha12>: both clip lengths, one model
# load), resubmitted only after a preempt (users' jobs go first) or when it ran out of time with a length left
# (exit 7), at most 3 tries; any other end stops for a worker to read. A job that expired in the queue (a host
# reboot) is resubmitted too. A device fault stops it (no retry). blx04-submit.sh refuses while a FastH3 job of this
# task runs or waits there or the queue is full, and chain_job tries again.
# Relaunch unchanged after a reboot: chainlib adopts jobs already submitted.
# Launch: ttp detach chain966 --idle-ok "waits on the blx04 broker" -- bash <this file> <sha12 of the tree snapshot> [first try]
# [first try] (default 1): 2 or 3 after a job that failed on the driver and was fixed (its lengths done are kept).
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t966; P=/home/smarton/fasth3/tt-metal/tt-project
SNAP=${1:?sha12 of the tree snapshot}
N=chain966
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=400; CHAIN_SUBMIT_WAIT=45; CHAIN_PLAN=1
ok=0; FAIL=1
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; [ $ok = 1 ] && rc=0; echo $rc > "$M"' EXIT
spec=$D/spec.txt
printf 'ID=t966-setup\nTASK=t966\nCONFIG=t966-setup\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run966.sh %s\n' \
  $R $P/t636/env636.yaml $D $SNAP > $spec
for t in $(seq ${2:-1} 3); do
  [ -e $R/out/complete ] && { ok=1; break; }
  rc=0; chain_job setup.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
  echo "setup.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc done=$([ -e $R/out/complete ] && echo yes || echo no) box=blx04 $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
  [ -e $R/out/complete ] && { ok=1; break; }
  [ -n "$CHAIN_JOB_ID" ] || break
  L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1) || true
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    echo "device fault after job $CHAIN_JOB_ID: stopped, no retry" >> $D/$N.results; FAIL=99; break; fi
  if [ "${CHAIN_JOB_EXIT:--}" = 7 ]; then sleep 45
  elif [ "${CHAIN_JOB_EXIT:--}" = - ] && echo "$CHAIN_JOB_STATUS" | grep -qiE 'preempt|killed|cancel|expired'; then sleep 120
  else break; fi
done
k=failure; [ $ok = 1 ] && k=result
ttp progress report $k --key t966-setup "ref2va on the landing head $SNAP: ok=$ok, last job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT" || true
echo "chain done ok=$ok $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
