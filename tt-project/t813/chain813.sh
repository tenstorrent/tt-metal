#!/bin/bash
# t813 chain on blx04: the one two-arm broker job of spec-ab.txt, resubmitted (at most 3 tries) only when the broker
# preempted or killed it; any other ending stops the chain (steer 3077.3: no added jobs).
# Relaunch unchanged after a reboot: chainlib adopts a job already submitted. Writes ab.done (its exit code) at the end.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t813
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/ab.done; rm -f "$M"
CHAIN_STATE=$D/ab.state; CHAIN_LOG=$D/ab.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=320; CHAIN_SUBMIT_WAIT=45
trap 'echo $? > "$M"' EXIT
[ -e $R/out/ab/done ] && { echo "ab already done" >> $D/ab.results; exit 0; }
for t in 1 2 3; do
  rc=0; chain_job ab.$t $D/blx04-submit.sh $D/spec-ab.txt < /dev/null || rc=$?
  echo "ab.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc rows=$(cat $R/out/ab/results.jsonl 2>/dev/null | wc -l) done=$([ -e $R/out/ab/done ] && echo 1 || echo 0) $(TZ=America/Los_Angeles date '+%m-%d %H:%M PST')" >> $D/ab.results
  [ -n "$CHAIN_JOB_ID" ] || exit 11
  [ -e $R/out/ab/done ] && exit 0
  L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    echo "device fault after job $CHAIN_JOB_ID: stopped, no retry" >> $D/ab.results; exit 99; fi
  echo "$CHAIN_JOB_STATUS" | grep -qiE 'preempt|killed|cancel' || exit 1
  sleep 45  # box order: let the other FastH3 chains in first
done
exit 1
