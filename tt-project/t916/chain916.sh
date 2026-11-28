#!/bin/bash
# t916 chain on blx04, third round (chain916c): ONE broker job (run916.sh <commit>: one model load, both ring
# attention matmul fidelities as blocks, LightX2V with Sol by default, 6 s and 10 s, text and image jobs),
# preemptable, 600 s. A job a user's job killed before or during its clips is submitted again (the driver resumes
# after the timed clips kept), 3 submits in all; a job that ran to its own end is never submitted again, clips
# left or not. Users' jobs and the other FastH3 chains share the broker: blx04-submit.sh refuses while a FastH3
# job runs or waits there, and chain_job tries again.
#   chain916.sh <full commit sha> [chain name=chain916c] [tag=tip] [tasks=t2v,fl2v] [image job stages=2,2]
#               [arms=lofi,hifi]
# chain916e (tag ref, arms dense): the same cells and seeds with Sol off at HiFi2, for the background-stability rows.
# chain916d (tag tip1, tasks fl2v, stages 1,3): the image cells again on the head rebased over #974, where
# LightX2V image jobs keep one dense Sol step by default; half the blocks of chain916c.
# Relaunch unchanged after a reboot: chainlib adopts jobs already submitted. A device fault stops it (no retry).
set -eo pipefail
SHA=${1:?commit}
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t916; P=/home/smarton/fasth3/tt-metal/tt-project
N=${2:-chain916c}; TAG=${3:-tip}; O=$R/out/$TAG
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
gens() { [ -f $O/results.jsonl ] && wc -l < $O/results.jsonl || echo 0; }
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { echo "blx04 still held or not healthy after 8 h: nothing submitted" >> $D/$N.results; FAIL=11; exit 0; }
  sleep 120; done
mkdir -p $R
spec=$D/spec-$TAG.txt
printf 'ID=t916-%s\nTASK=t916\nCONFIG=t916-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run916.sh %s 0,1 %s %s %s %s\n' \
  $TAG $TAG $R $P/t636/env636.yaml $D "$SHA" $TAG "${4:-t2v,fl2v}" "${5:-2,2}" "${6:-lofi,hifi}" > $spec
for t in 1 2 3; do
  [ ! -e $O/done ] || break
  before=$(gens); rc=0; chain_job $TAG.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
  if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
    printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
    ttp progress report failure --key t916-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
    FAIL=99; exit 0
  fi
  echo "$TAG.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc done=$([ -e $O/done ] && echo yes || echo no) gens=$before->$(gens) box=blx04 $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
  [ -n "$CHAIN_JOB_ID" ] || break
  # killed: a user's job took the box (users go first); the next try waits its turn and resumes
  [ "$CHAIN_JOB_STATUS" = killed ] || break
  sleep 120
done
if [ -e $O/done ]; then ttp progress report result --key t916-$TAG "all blocks done, $(gens) gens" || true
else FAIL=1; echo "not finished: $(gens) gens" >> $D/$N.results
  ttp progress report failure --key t916-$TAG "not finished: $(gens) gens recorded" || true; fi
echo "chain done fail=$FAIL $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
