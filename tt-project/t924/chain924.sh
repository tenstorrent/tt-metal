#!/bin/bash
# t924 chain on blx04 (from t914's chain914.sh): one broker job at a time (run924.sh; drive_t924.py is resumable).
# Waits for the CPU reference (ref924.py), then submits the job again while work is left and the last one ended
# clean and added files. At most 5 jobs that did work (the task's box budget: 5 jobs, 45 box-minutes). A job that
# fails stops the line: its log says why. Users' jobs and the other FastH3 chains share the broker: blx04-submit.sh
# refuses while a FastH3 job runs or waits there, and chain_job tries again. Relaunch unchanged after a reboot:
# chainlib adopts jobs already submitted. A device fault stops it (no retry). The CPU post step follows.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t924; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain924
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=400; CHAIN_SUBMIT_WAIT=45; CHAIN_PLAN=5
FAIL=0; RAN=0; MAXRAN=5
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
made() {  # what the jobs have saved so far
  echo $(($(find $R/out -maxdepth 2 \( -name pcc.json -o -path '*/sol/c14_s?.npy' -o -path '*/today/c14_s?.npy' \) | wc -l) + $(cat $R/out/results.jsonl 2>/dev/null | wc -l)))
}
finished() { [ -e $R/out/done ]; }

n=0; until [ -e $R/ref/done ]; do
  n=$((n + 1)); [ $n -le 120 ] || { echo "no CPU reference after 2 h: nothing submitted $(now)" >> $D/$N.results; FAIL=12; exit 0; }
  sleep 60; done
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { echo "blx04 still held or not healthy after 8 h: nothing submitted" >> $D/$N.results; FAIL=11; exit 0; }
  sleep 120; done
mkdir -p $R/out
spec=$D/spec-sol.txt; ok=0
printf 'ID=t924-%s\nTASK=t924\nCONFIG=t924-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run924.sh\n' \
  sol sol $R $P/t636/env636.yaml $D > $spec
finished && ok=1
for t in $(seq 8); do
  [ $ok = 0 ] || break
  [ $RAN -lt $MAXRAN ] || { echo "sol.$t not submitted: $MAXRAN jobs did work already" >> $D/$N.results; break; }
  before=$(made); rc=0; chain_job sol.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
  if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
    printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
    ttp progress report failure --key t924-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
    FAIL=99; exit 0
  fi
  echo "sol.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc done=$(finished && echo yes || echo no) files=$before->$(made) box=blx04 $(now)" >> $D/$N.results
  [ -n "$CHAIN_JOB_ID" ] || break
  [ "$(made)" -le "$before" ] || RAN=$((RAN + 1))
  finished && { ok=1; break; }
  sleep 45  # box order: let the other chains' submits in first
  # killed: a user's job took the box (users go first); the next try waits its turn
  [ "$CHAIN_JOB_STATUS" = killed ] && { sleep 120; continue; }
  [ "$CHAIN_JOB_EXIT" = 0 ] || { echo "sol.$t failed: line stopped (see $R/out/batch/run.last.log)" >> $D/$N.results; break; }
  [ "$(made)" -gt "$before" ] || { echo "sol.$t made no progress: line stopped" >> $D/$N.results; break; }
done
k=failure; [ $ok = 1 ] && k=result
ttp progress report $k --key t924-sol "sol ok=$ok, last job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT" || true
[ $ok = 1 ] || { FAIL=$((FAIL + 1)); echo "sol failed" >> $D/$N.results; }
if [ $ok = 1 ]; then
  $P/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I $D/post924.py \
    --solref $P/t915/solref915.py --out $R/out > $D/$N.post.log 2>&1 \
    || { FAIL=$((FAIL + 1)); echo "post step failed (see $D/$N.post.log)" >> $D/$N.results; }
fi
echo "chain done fail=$FAIL ran=$RAN $(now)" >> $D/$N.results
