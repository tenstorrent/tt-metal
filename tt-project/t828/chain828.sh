#!/bin/bash
# t828 chain on blx04: one broker job at a time (run828.sh: one model load, dense and Sol of every cell that fits),
# each line resubmitted while arms are left and the last job added gens. Users' jobs and the other FastH3 chains
# share the broker: blx04-submit.sh refuses while a FastH3 job runs or waits there, and chain_job tries again.
# Lines, in order (the main Sol arm of all 16 cells first):
#   v1main    10Eros-Max v1.0: 10 s text (dense, card13), 6 s image (dense, card13, c@1.97), 10 s image (dense, card13)
#   hf        HyperFlow: 10 s text and image (dense, hf), on the tree with the pre-pass fix
#   v1second  10Eros-Max v1.0: 10 s text and image at c@1.97 (the second Sol column)
# After every job refresh828.sh rebuilds the sheet (new cells only) and the page.
# Relaunch unchanged after a reboot: chainlib adopts jobs already submitted. A device fault stops it (no retry).
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t828; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain828
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=160; CHAIN_SUBMIT_WAIT=45; CHAIN_PLAN=4
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
left() {  # <ckpt> <cells> <seeds>
  local cell model frames arms tasks arm n=0
  for cell in ${2//,/ }; do IFS=: read -r model frames arms tasks <<<"$cell"
    for arm in ${arms//+/ }; do [ -e $R/out/$1/${model}_f$frames/$arm/done.$tasks.${3//,/+} ] || n=$((n + 1)); done; done
  echo $n
}
gens() { local cell model frames arms tasks n=0 f; for cell in ${2//,/ }; do IFS=: read -r model frames arms tasks <<<"$cell"
  for f in $R/out/$1/${model}_f$frames/*/results.jsonl; do [ -f "$f" ] && n=$((n + $(wc -l < "$f"))); done; done; echo $n; }
line() {  # <key> <ckpt> <cells> <tries> <seeds>
  local key=$1 ck=$2 cells=$3 tries=$4 seeds=$5 spec=$D/spec-$1.txt ok=0 t before rc ev k
  [ "$(left $ck $cells $seeds)" != 0 ] || { echo "$key already done" >> $D/$N.results; return 0; }
  printf 'ID=t828-%s\nTASK=t828\nCONFIG=t828-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run828.sh %s %s %s\n' \
    "$key" "$key" $R $P/t636/env636.yaml $D $ck "$cells" "$seeds" > $spec
  for t in $(seq $tries); do
    before=$(gens $ck $cells); rc=0; chain_job $key.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$key" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t828-safety "device fault after our job $CHAIN_JOB_ID ($key): stopped, no retry" || true
      FAIL=99; exit 0
    fi
    echo "$key.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc arms_left=$(left $ck $cells $seeds) gens=$before->$(gens $ck $cells) box=blx04 $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
    [ -n "$CHAIN_JOB_ID" ] || break
    bash $D/refresh828.sh >> $D/refresh.log 2>&1 || echo "refresh after $key.$t rc=$?" >> $D/$N.results
    [ "$(left $ck $cells $seeds)" = 0 ] && { ok=1; break; }
    sleep 45  # box order: let the other chains' submits in first
    if [ "$(gens $ck $cells)" -le "$before" ]; then
      # killed before its first clip: a user's job took the box (users go first); the next try waits its turn
      [ "$CHAIN_JOB_STATUS" = killed ] && { sleep 120; continue; }
      echo "$key.$t made no progress: line stopped" >> $D/$N.results; break
    fi
  done
  k=failure; [ $ok = 1 ] && k=result
  ttp progress report $k --key t828-$key "$key ok=$ok arms left $(left $ck $cells $seeds), last job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT" || true
  # the owed order's progress record (o144): a line's clips on disk are the evidence
  [ $ok = 1 ] && { ttp obligation progress o144 "t828 line $key done on blx04 (last job $CHAIN_JOB_ID): clips under $R/out/$ck, sheet rebuilt" || true; }
  [ $ok = 1 ] || { FAIL=$((FAIL + 1)); echo "$key failed" >> $D/$N.results; }
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { echo "blx04 still held or not healthy after 8 h: nothing submitted" >> $D/$N.results; FAIL=11; exit 0; }
  sleep 120; done
line v1main v1 "eros8:243:dense+card13:t2v,eros8:158:dense+card13+c@1.97:fl2v,eros8:243:dense+card13:fl2v" 4 0,1
line hf hf "hyperflow:243:dense+hf:t2v,hyperflow:243:dense+hf:fl2v" 4 0,1
[ -e $D/$N.safety_stop ] || line v1second v1 "eros8:243:c@1.97:t2v+fl2v" 2 0,1
echo "chain done fail=$FAIL $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
