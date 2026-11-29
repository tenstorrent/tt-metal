#!/bin/bash
# t1003 chain on blx04 (from t916/chain916.sh): one broker job a tag (run1003.sh <commit> <tag>: one model load,
# LightX2V on the landing head, the default path first, then the comparison arms), preemptable, 600 s, one after
# another. A job a user's job killed before or during its clips is submitted again (the driver resumes after the
# timed clips kept), 3 submits a tag at most; a job that ran to its own end is never submitted again, clips left
# or not. Users' jobs and the other FastH3 chains share the broker: blx04-submit.sh refuses while the box is held,
# and chain_job tries again.
#   chain1003.sh <full commit sha> <chain name> <tag> [<tag>...]
# Relaunch unchanged after a reboot: chainlib adopts jobs already submitted. A device fault stops it (no retry).
set -eo pipefail
SHA=${1:?commit}; N=${2:?chain name}; shift 2
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1003; P=/home/smarton/fasth3/tt-metal/tt-project
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=400; CHAIN_SUBMIT_WAIT=45; CHAIN_PLAN=1
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { echo "blx04 still held or not healthy after 8 h: nothing submitted" >> $D/$N.results; FAIL=11; exit 0; }
  sleep 120; done
for TAG in "$@"; do
  O=$R/out/$TAG
  gens() { [ -f $O/results.jsonl ] && wc -l < $O/results.jsonl || echo 0; }
  spec=$D/spec-$TAG.txt
  printf 'ID=t1003-%s\nTASK=t1003\nCONFIG=t1003-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1003.sh %s %s\n' \
    $TAG $TAG $R $P/t636/env636.yaml $D "$SHA" $TAG > $spec
  for t in 1 2 3; do
    [ ! -e $O/done ] || break
    before=$(gens); rc=0; chain_job $TAG.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t1003-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
      FAIL=99; exit 0
    fi
    echo "$TAG.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc done=$([ -e $O/done ] && echo yes || echo no) gens=$before->$(gens) box=blx04 $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
    [ -n "$CHAIN_JOB_ID" ] || break
    # killed: a user's job took the box (users go first); the next try waits its turn and resumes
    [ "$CHAIN_JOB_STATUS" = killed ] || break
    sleep 120
  done
  # a job that failed (not out of time: that one exits 0) stops the chain: the next tag would fail the same way
  if [ "$CHAIN_JOB_EXIT" != 0 ] || [ -z "$CHAIN_JOB_ID" ]; then FAIL=1; echo "$TAG: stopped, job exit $CHAIN_JOB_EXIT" >> $D/$N.results; break; fi
  [ -e $O/done ] || echo "$TAG: clips left, $(gens) gens recorded" >> $D/$N.results
done
echo "chain done fail=$FAIL $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
