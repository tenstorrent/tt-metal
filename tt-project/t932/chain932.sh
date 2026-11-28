#!/bin/bash
# t932 chain on blx04 (from t880's chain880.sh): one broker job at a time (run932.sh: one model load, one clip
# length, step cache off and on per clip), resubmitted while clips are left and the last job added clips. Users' jobs
# and the other FastH3 chains share the broker: blx04-submit.sh refuses while a FastH3 job runs or waits there, and
# chain_job tries again. Two lines: 6 s (158 frames), then 10 s (243 frames).
# Relaunch unchanged after a reboot: chainlib adopts jobs already submitted. A device fault stops it (no retry).
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t932; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain932
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=160; CHAIN_SUBMIT_WAIT=45; CHAIN_PLAN=9
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
gens() { { ls $R/out/f$1/gen_*.json 2>/dev/null || true; } | wc -l; }
line() {  # <frames> <tries>
  local fr=$1 tries=$2 key=f$1 spec=$D/spec-f$1.txt ok=0 t before rc ev k
  [ ! -e $R/out/$key/complete ] || { echo "$key already done" >> $D/$N.results; return 0; }
  printf 'ID=t932-%s\nTASK=t932\nCONFIG=t932-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run932.sh %s\n' \
    "$key" "$key" $R $P/t636/env636.yaml $D "$fr" > $spec
  for t in $(seq $tries); do
    before=$(gens $fr); rc=0; chain_job $key.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$key" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t932-safety "device fault after our job $CHAIN_JOB_ID ($key): stopped, no retry" || true
      FAIL=99; exit 0
    fi
    echo "$key.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc done=$([ -e $R/out/$key/complete ] && echo yes || echo no) gens=$before->$(gens $fr) box=blx04 $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
    [ -n "$CHAIN_JOB_ID" ] || break
    [ -e $R/out/$key/complete ] && { ok=1; break; }
    sleep 45  # box order: let the other chains' submits in first
    if [ "$(gens $fr)" -le "$before" ]; then
      # killed before its first clip (a user's job took the box: users go first) or expired in the queue (the host rebooted): the next try waits its turn
      case $CHAIN_JOB_STATUS in killed|expired) sleep 120; continue ;; esac
      echo "$key.$t made no progress: line stopped" >> $D/$N.results; break
    fi
  done
  k=failure; [ $ok = 1 ] && k=result
  ttp progress report $k --key t932-$key "$key ok=$ok, last job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT" || true
  [ $ok = 1 ] || { FAIL=$((FAIL + 1)); echo "$key failed" >> $D/$N.results; }
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { echo "blx04 still held or not healthy after 8 h: nothing submitted" >> $D/$N.results; FAIL=11; exit 0; }
  sleep 120; done
mkdir -p $R
line 158 6
line 243 9
echo "chain done fail=$FAIL $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
