#!/bin/bash
# t932 e2e chain on blx04 (from t927's chain927.sh): one broker job at a time (e2e932.sh: one model load, the clips of
# one plan on a default-on commit's own code), resubmitted while its `complete` marker is missing and jobs still add
# clips; stops at a failed job. Relaunch unchanged after a reboot: chainlib adopts jobs already submitted.
# Usage: chain932e.sh <commit> <frames> <plan: mode:case:seed:arm,...> [cases folder]
# Launch: ttp detach --step none --idle-ok "waits on the blx04 broker" chain932e -- bash <this folder>/chain932e.sh ...
set -eo pipefail
COMMIT=${1:?commit}; FR=${2:?frames}; PL=${3:?plan}; CS=${4:-}
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t932; P=/home/smarton/fasth3/tt-metal/tt-project
sha=$(git -C $P/worktrees/t932 rev-parse "$COMMIT^{commit}"); key=e2e-${sha:0:9}-f$FR; N=chain932-$key
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_PLAN=1
# a refused submit (users and other FastH3 work go first) is retried every 60 s
CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
O=$R/e2e/${sha:0:9}_f$FR; spec=$D/spec-$key.txt; ok=0
gens() { { ls $O/gen_*.json 2>/dev/null || true; } | wc -l; }
printf 'ID=t932-%s\nTASK=t932\nCONFIG=t932-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/e2e932.sh %s %s %s%s\n' \
  "$key" "$key" $R $P/t636/env636.yaml $D "$sha" "$FR" "$PL" "${CS:+ $CS}" > $spec
for t in 1 2 3 4; do
  [ ! -e $O/complete ] || { ok=1; break; }
  before=$(gens); rc=0; chain_job $key.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
  if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
    printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$key" "$ev" > $D/$N.safety_stop
    ttp progress report failure --key t932-safety "device fault after our job $CHAIN_JOB_ID ($key): stopped, no retry" || true
    FAIL=99; exit 0
  fi
  echo "$key.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc done=$([ -e $O/complete ] && echo yes || echo no) gens=$before->$(gens) box=blx04 $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
  [ -n "$CHAIN_JOB_ID" ] || break
  [ ! -e $O/complete ] || { ok=1; break; }
  # killed (a user's job took the box: users go first) or expired in the queue: the next try waits its turn
  case $CHAIN_JOB_STATUS in killed|expired) sleep 120; continue ;; esac
  [ "$(gens)" -gt "$before" ] || { echo "$key.$t made no progress: stopped" >> $D/$N.results; break; }
  [ "$CHAIN_JOB_EXIT" = 0 ] || { echo "$key.$t failed: stopped" >> $D/$N.results; break; }
done
k=failure; [ $ok = 1 ] && k=result
ttp progress report $k --key t932-$key "$key ok=$ok, last job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT gens=$(gens)" || true
[ $ok = 1 ] || FAIL=1
echo "chain done fail=$FAIL $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
