#!/bin/bash
# t998 chain on blx04 (from t990's chain990.sh): the one broker job of the landing check (run998.sh, 600 s limit,
# budget 570). A job a user's job preempted (status killed) is resubmitted and resumes, at most 3 tries. A job that
# ran out of its own time (exit 7, not killed) is not resubmitted.
#   chain998.sh <commit> <6|10>
# Launch: ttp detach chain998 --idle-ok "waits on the blx04 broker" -- bash tt-project/t998/chain998.sh <commit> <6|10>
# State: chain998.state, results: chain998.results, end marker: chain998.done (0 = the job ended 0)
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t998; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain998; SHA=${1:?commit}; LEN=${2:?6 or 10}
export FH_URGENT_TASK=t998
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=160; CHAIN_SUBMIT_WAIT=45; CHAIN_PLAN=1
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
spec=$D/spec-land$LEN.txt
printf 'ID=t998-land%s\nTASK=t998\nCONFIG=t998-land%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run998.sh %s %s\n' \
  $LEN $LEN $R $P/t636/env636.yaml $D "$SHA" $LEN > $spec
for t in 1 2 3; do
  rc=0; chain_job land$LEN.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
  if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
    printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
    ttp progress report failure --key t998-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
    FAIL=99; exit 0
  fi
  echo "land$LEN.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04 $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
  [ "$CHAIN_JOB_EXIT" = 0 ] && break
  [ "$CHAIN_JOB_STATUS" = killed ] || break
  sleep 120  # a user's job took the box (users go first): the next try waits its turn and resumes
done
k=failure; [ "$CHAIN_JOB_EXIT" = 0 ] && k=result
ttp progress report $k --key t998-land$LEN "blx04 job $CHAIN_JOB_ID (landing check, $LEN s, at ${SHA:0:11}): exit=$CHAIN_JOB_EXIT status=$CHAIN_JOB_STATUS" || true
[ "$CHAIN_JOB_EXIT" = 0 ] || { FAIL=1; echo "land$LEN ended $CHAIN_JOB_EXIT" >> $D/$N.results; }
echo "chain done fail=$FAIL $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
