#!/bin/bash
# t908 chain on blx04 (from t880's chain880.sh): one broker job at a time (run908.sh: one model load, one clip
# length, HyperFlow dense and two Sol arms as blocks, text and image jobs), resubmitted while clips are left and the
# last job added gens. At most 3 jobs that ran clips in a launch (the task's box budget, about 30 box-minutes): 6 s
# (158 frames) fits one, 10 s (243 frames) needs two. Users' jobs and the other FastH3 chains share the broker:
# blx04-submit.sh refuses while a FastH3 job runs or waits there, and chain_job tries again.
# Relaunch unchanged after a reboot: chainlib adopts jobs already submitted. A device fault stops it (no retry).
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t908; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain908
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=400; CHAIN_SUBMIT_WAIT=45; CHAIN_PLAN=3
FAIL=0; RAN=0; MAXRAN=3
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
gens() { [ -f $R/out/$1/results.jsonl ] && wc -l < $R/out/$1/results.jsonl || echo 0; }
line() {  # <frames> <tries> [<key> <seeds> <jobs> <arms>]: the last four name a cell of its own
  local fr=$1 tries=$2 key=${3:-f$1} ok=0 t before rc ev k; local spec=$D/spec-$key.txt
  [ ! -e $R/out/$key/done ] || { echo "$key already done" >> $D/$N.results; return 0; }
  printf 'ID=t908-%s\nTASK=t908\nCONFIG=t908-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run908.sh %s\n' \
    "$key" "$key" $R $P/t636/env636.yaml $D "$fr${3:+ $4 $5 $6 $3}" > $spec
  for t in $(seq $tries); do
    [ $RAN -lt $MAXRAN ] || { echo "$key.$t not submitted: $MAXRAN jobs ran clips already" >> $D/$N.results; break; }
    before=$(gens $key); rc=0; chain_job $key.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$key" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t908-safety "device fault after our job $CHAIN_JOB_ID ($key): stopped, no retry" || true
      FAIL=99; exit 0
    fi
    echo "$key.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc done=$([ -e $R/out/$key/done ] && echo yes || echo no) gens=$before->$(gens $key) box=blx04 $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
    [ -n "$CHAIN_JOB_ID" ] || break
    [ "$(gens $key)" -le "$before" ] || RAN=$((RAN + 1))
    [ -e $R/out/$key/done ] && { ok=1; break; }
    sleep 45  # box order: let the other chains' submits in first
    if [ "$(gens $key)" -le "$before" ]; then
      # killed before its first clip: a user's job took the box (users go first); the next try waits its turn
      [ "$CHAIN_JOB_STATUS" = killed ] && { sleep 120; continue; }
      echo "$key.$t made no progress: line stopped" >> $D/$N.results; break
    fi
  done
  k=failure; [ $ok = 1 ] && k=result
  ttp progress report $k --key t908-$key "$key ok=$ok, last job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT" || true
  [ $ok = 1 ] || { FAIL=$((FAIL + 1)); echo "$key failed" >> $D/$N.results; }
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { echo "blx04 still held or not healthy after 8 h: nothing submitted" >> $D/$N.results; FAIL=11; exit 0; }
  sleep 120; done
mkdir -p $R
line 158 3
line 243 4
# user msg #1388: the 10 s image job on 4 more seeds, dense and the kept recipe (one job; a second if it is cut)
line 243 2 f243img 2,3,4,5 fl2v dense,hf3
echo "chain done fail=$FAIL ran=$RAN $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
