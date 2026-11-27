#!/bin/bash
# t807 chain on blx04: one broker job at a time (run807.sh: one model load, every arm that fits), each line
# resubmitted while arms are left and the last job added gens. Users' jobs and the other FastH3 chains share the
# broker: blx04-submit.sh refuses while a FastH3 job runs or waits there, and chain_job tries again.
# Lines, in order (the checkpoint sulphur serves first):
#   v1    v1.0, 6 s: dense, card13, card10, three probes of the card schedule at other taus (cold gen only: the
#         measured share of key blocks kept), wf10, d1 at 8 forwards; dense, card13, card10, wf10, d1 at 4; seeds 0-4
#   hit   v1.0, 6 s: the card schedule at the taus fit807.py finds for 13% and 10% kept (only where card13 or
#         card10 is more than 3 points off), 8 and 4 forwards, seeds 0-4
#   p10   v1.0, 10 s, 8 forwards, seed 0: dense and the arms eval807.py picks (the PSNR and audio gate; at most 4),
#         3 repetitions each, alternating in one job
#   b7    beta7, 6 s: card13, card10, wf10 at 8 and 4 forwards, seeds 0-1 (dense and d1 are #772's clips, linked)
# Then eval807.py over everything, with stills. A line that fails stops the chain (the lines share one driver).
# Relaunch unchanged after a reboot: chainlib adopts jobs already submitted. A device fault stops it (no retry).
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t807; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain807; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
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
left() {  # <ckpt> <cells> <mark>
  local cell model frames arms arm n=0
  for cell in ${2//,/ }; do IFS=: read -r model frames arms <<<"$cell"
    for arm in ${arms//+/ }; do [ -e $R/out/$1/${model}_f$frames/$arm/$3 ] || n=$((n + 1)); done; done
  echo $n
}
gens() { local cell model frames arms n=0 f; for cell in ${2//,/ }; do IFS=: read -r model frames arms <<<"$cell"
  for f in $R/out/$1/${model}_f$frames/*/results.jsonl; do [ -f "$f" ] && n=$((n + $(wc -l < "$f"))); done; done; echo $n; }
line() {  # <key> <ckpt> <cells> <tries> <seeds>
  local key=$1 ck=$2 cells=$3 tries=$4 seeds=$5 mark=done.${5//,/+} spec=$D/spec-$1.txt ok=0 t before rc ev k
  [ "$(left $ck $cells $mark)" != 0 ] || { echo "$key already done" >> $D/$N.results; return 0; }
  printf 'ID=t807-%s\nTASK=t807\nCONFIG=t807-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run807.sh %s %s %s\n' \
    "$key" "$key" $R $P/t636/env636.yaml $D $ck "$cells" "$seeds" > $spec
  for t in $(seq $tries); do
    before=$(gens $ck $cells); rc=0; chain_job $key.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$key" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t807-safety "device fault after our job $CHAIN_JOB_ID ($key): stopped, no retry" || true
      FAIL=99; exit 0
    fi
    echo "$key.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc arms_left=$(left $ck $cells $mark) box=blx04 $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
    [ -n "$CHAIN_JOB_ID" ] || break
    sleep 45  # box order: let the other chains' submits in first
    [ "$(left $ck $cells $mark)" = 0 ] && { ok=1; break; }
    if [ "$(gens $ck $cells)" -le "$before" ]; then
      # killed before its first clip: a user's job took the box (users go first); the next try waits its turn
      [ "$CHAIN_JOB_STATUS" = killed ] && { sleep 120; continue; }
      echo "$key.$t made no progress: line stopped" >> $D/$N.results; break
    fi
  done
  k=failure; [ $ok = 1 ] && k=result
  ttp progress report $k --key t807-$key "$key ok=$ok arms left $(left $ck $cells $mark), last job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT" || true
  # the owed order's progress record (o130): a line's rows on disk are the evidence
  [ $ok = 1 ] && { ttp obligation progress o130 "t807 line $key done on blx04 (last job $CHAIN_JOB_ID): rows under $R/out/$ck" || true; }
  [ $ok = 1 ] || { FAIL=$((FAIL + 1)); echo "$key failed: chain stopped" >> $D/$N.results; exit 0; }
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { echo "blx04 still held or not healthy after 8 h: nothing submitted" >> $D/$N.results; FAIL=11; exit 0; }
  sleep 120; done
A8=eros8:158; A4=eros4:158
line v1 v1 "$A8:dense+card13+card10+p@1.5+p@1.8+p@2.2+wf10+d1,$A4:dense+card13+card10+wf10+d1" 6 0,1,2,3,4
hit=$($PY -I $D/fit807.py $R/out/v1/eros8_f158 $D/fit.json | sed -n 's/^HIT=//p') || hit=
echo "fit: hit arms '${hit}' ($(tr -d '\n' < $D/fit.json 2>/dev/null | cut -c1-400))" >> $D/$N.results
[ -z "$hit" ] || line hit v1 "$A8:$hit,$A4:$hit" 3 0,1,2,3,4
nice -n 19 $PY -I $D/eval807.py --ckpt v1 --pick 4 > $D/eval-v1.md 2> $D/eval-v1.err || echo "eval807 v1 rc=$?" >> $D/$N.results
pick=$(sed -n 's/^PICK=//p' $D/eval-v1.md); date -u '+%F %T UTC' > $D/eval-v1.done
echo "10 s row arms: '${pick}'" >> $D/$N.results
if [ -n "$pick" ]; then
  cells=eros8:243:; sep=
  for r in 1 2 3; do cells="$cells${sep}dense.r$r"; sep=+; for a in ${pick//+/ }; do cells="$cells+$a.r$r"; done; done
  line p10 v1 "$cells" 5 0
fi
line b7 b7 "$A8:card13+card10+wf10,$A4:card13+card10+wf10" 3 0,1
nice -n 19 $PY -I $D/eval807.py --stills > $D/eval-final.md 2> $D/eval-final.err || { echo "eval807 final rc=$?" >> $D/$N.results; FAIL=$((FAIL + 1)); }
echo "chain done $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
