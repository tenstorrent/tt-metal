#!/bin/bash
# t990 chain on blx04 (from #960's chain960.sh): one broker job per label, one at a time, in the order given.
#   chain990.sh <name> <commit> <label>...   labels: m6 s6 m10 b6 ch6 cb6 (600 s limit each, budget 570; run990.sh)
# A job a user's job preempted (status killed) is resubmitted and resumes, at most 3 tries a label. A job that ran
# out of its own time (exit 7, not killed) is not resubmitted: its clips so far count; name the label again to resume it.
# Launch: ttp detach chain990<name> --idle-ok "waits on the blx04 broker" -- bash tt-project/t990/chain990.sh <name> <commit> <label>...
# State: chain990<name>.state, results: chain990<name>.results, end marker: chain990<name>.done (0 = every label ended 0)
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t990; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain990${1:?name}; SHA=${2:?commit}; shift 2
export FH_URGENT_TASK=t990
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=160; CHAIN_SUBMIT_WAIT=45; CHAIN_PLAN=$#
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
clips() { ls $R/out/*/*.mp4 2>/dev/null | grep -vc '\.tmp\.mp4' || true; }
for label in "$@"; do
  limit=600; budget=
  spec=$D/spec-$label.txt
  printf 'ID=t990-%s\nTASK=t990\nCONFIG=t990-%s\nTIMEOUT=%s\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run990.sh %s %s%s\n' \
    "$label" "$label" "$limit" $R $P/t636/env636.yaml $D "$label" "$SHA" "${budget:+ $budget}" > $spec
  for t in 1 2 3; do
    rc=0; chain_job $label.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$label" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t990-safety "device fault after our job $CHAIN_JOB_ID ($label): stopped, no retry" || true
      FAIL=99; exit 0
    fi
    echo "$label.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc clips=$(clips) box=blx04 $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
    [ "$CHAIN_JOB_EXIT" = 0 ] && break
    [ "$CHAIN_JOB_STATUS" = killed ] || break
    sleep 120  # a user's job took the box (users go first): the next try waits its turn and resumes
  done
  k=failure; [ "$CHAIN_JOB_EXIT" = 0 ] && k=result
  ttp progress report $k --key t990-$label "blx04 job $CHAIN_JOB_ID ($label at ${SHA:0:11}): exit=$CHAIN_JOB_EXIT status=$CHAIN_JOB_STATUS, clips kept $(clips)" || true
  [ "$CHAIN_JOB_EXIT" = 0 ] || { FAIL=$((FAIL + 1)); echo "$label ended $CHAIN_JOB_EXIT" >> $D/$N.results; }
  touch $D/$N.$label.end
done
echo "chain done fail=$FAIL $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
