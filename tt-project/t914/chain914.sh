#!/bin/bash
# t914 chain on blx04 (from t908's chain908.sh): one broker job at a time (run914.sh: one model load each).
#   dump  HyperFlow, 2 seeds at 243 frames: the latents the VAE-only arms decode (second-model check)
#   vae   the saved 10Eros and HyperFlow latents decoded in the default, o32, lofi and both arms: planes and timings
# A job is submitted again while work is left and the last one added files. At most 3 jobs that did work in all (the
# task's box budget). If the dump fails, the vae line still runs the 10Eros cells. Users' jobs and the other FastH3
# chains share the broker: blx04-submit.sh refuses while a FastH3 job runs or waits there, and chain_job tries again.
# Relaunch unchanged after a reboot: chainlib adopts jobs already submitted. A device fault stops it (no retry).
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t914; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain914
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=400; CHAIN_SUBMIT_WAIT=45; CHAIN_PLAN=3
FAIL=0; RAN=0; MAXRAN=2  # dump.1 (job 977) already did work before the 23:15 PST host reboot: 3 jobs in all
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
made() {  # files a job of this line has written so far
  case $1 in
    dump) find $R/lat -maxdepth 1 -name 'c*_s*.pt' | wc -l;;
    vae) echo $(($(find $R/out -path '*/planes/*.npy' | wc -l) + $(cat $R/out/results.jsonl 2>/dev/null | wc -l)));;
  esac
}
finished() {
  case $1 in
    dump) [ -e $R/lat/done ];;
    vae) [ -e $R/out/done ] || { [ ! -e $R/lat/done ] && [ -e $R/out/done.eros ]; };;
  esac
}
line() {  # <dump|vae> <tries>
  local key=$1 tries=$2 spec=$D/spec-$1.txt ok=0 t before rc ev k
  ! finished $key || { echo "$key already done" >> $D/$N.results; return 0; }
  printf 'ID=t914-%s\nTASK=t914\nCONFIG=t914-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run914.sh %s\n' \
    "$key" "$key" $R $P/t636/env636.yaml $D "$key" > $spec
  for t in $(seq $tries); do
    [ $RAN -lt $MAXRAN ] || { echo "$key.$t not submitted: $MAXRAN jobs did work already" >> $D/$N.results; break; }
    before=$(made $key); rc=0; chain_job $key.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$key" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t914-safety "device fault after our job $CHAIN_JOB_ID ($key): stopped, no retry" || true
      FAIL=99; exit 0
    fi
    echo "$key.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc done=$(finished $key && echo yes || echo no) files=$before->$(made $key) box=blx04 $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
    [ -n "$CHAIN_JOB_ID" ] || break
    [ "$(made $key)" -le "$before" ] || RAN=$((RAN + 1))
    finished $key && { ok=1; break; }
    sleep 45  # box order: let the other chains' submits in first
    if [ "$(made $key)" -le "$before" ]; then
      # killed before its first file: a user's job took the box (users go first); the next try waits its turn
      [ "$CHAIN_JOB_STATUS" = killed ] && { sleep 120; continue; }
      echo "$key.$t made no progress: line stopped" >> $D/$N.results; break
    fi
  done
  k=failure; [ $ok = 1 ] && k=result
  ttp progress report $k --key t914-$key "$key ok=$ok, last job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT" || true
  [ $ok = 1 ] || { FAIL=$((FAIL + 1)); echo "$key failed" >> $D/$N.results; }
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { echo "blx04 still held or not healthy after 8 h: nothing submitted" >> $D/$N.results; FAIL=11; exit 0; }
  sleep 120; done
mkdir -p $R/lat $R/out
line dump 2
line vae 3
echo "chain done fail=$FAIL ran=$RAN $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
