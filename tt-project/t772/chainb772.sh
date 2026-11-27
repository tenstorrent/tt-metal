#!/bin/bash
# t772 batched chain on blx04: one broker job at a time for each line of a plan file (runb772.sh: one model load,
# every arm that fits), resubmitted while arms are left and the last job added gens, at most <tries> jobs per line.
# Before its first submit it waits (reading only) until blx04's broker is healthy (users and FastH3 share blx04, message 1064)
# and fasth3-box-health blx04 passes: users' H3 goes first (message 1042). Relaunch unchanged after a reboot:
# chainlib adopts jobs already submitted. A device fault stops it (no retry); a failed line is counted.
# Usage: chainb772.sh <plan>    plan lines: <key> <cells> <tries> [tasks] [seeds]
set -eo pipefail
PLAN=${1:?plan}; N=$(basename "$PLAN" .plan)
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t772; P=/home/smarton/fasth3/tt-metal/tt-project
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=160; CHAIN_SUBMIT_WAIT=45
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
left() {  # <cells> <mark>
  local cell model frames arms arm n=0
  for cell in ${1//,/ }; do IFS=: read -r model frames arms <<<"$cell"
    for arm in ${arms//+/ }; do [ -e $R/out/${model}_f$frames/$arm/$2 ] || n=$((n + 1)); done; done
  echo $n
}
gens() { local cell model frames arms n=0 f; for cell in ${1//,/ }; do IFS=: read -r model frames arms <<<"$cell"
  for f in $R/out/${model}_f$frames/*/results.jsonl; do [ -f "$f" ] && n=$((n + $(wc -l < "$f"))); done; done; echo $n; }
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { echo "blx04 still held or not healthy after 8 h: nothing submitted" >> $D/$N.results; FAIL=11; exit 0; }
  sleep 120; done
while read -r key cells tries tasks seeds; do
  case "$key" in ''|\#*) continue;; esac
  tasks=${tasks:-t2v,fl2v}; seeds=${seeds:-0,1}; mark=done.${tasks//,/+}.${seeds//,/+}; spec=$D/spec-$N-$key.txt; ok=0
  [ "$(left $cells $mark)" != 0 ] || { echo "$key already done" >> $D/$N.results; continue; }
  printf 'ID=t772-%s\nTASK=t772\nCONFIG=t772-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/runb772.sh %s %s %s\n' \
    "$key" "$key" $R $P/t636/env636.yaml $D $cells "$tasks" "$seeds" > $spec
  for t in $(seq $tries); do
    before=$(gens $cells); rc=0; chain_job $key.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$key" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t772-safety "device fault after our job $CHAIN_JOB_ID ($key): stopped, no retry" || true
      FAIL=99; exit 0
    fi
    echo "$key.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc arms_left=$(left $cells $mark) box=blx04" >> $D/$N.results
    [ -n "$CHAIN_JOB_ID" ] || break
    sleep 45  # box order: let the other chains' submits in first
    [ "$(left $cells $mark)" = 0 ] && { ok=1; break; }
    if [ "$(gens $cells)" -le "$before" ]; then
      # killed before its first clip: a user's job took the box (users go first); the next try waits its turn
      [ "$CHAIN_JOB_STATUS" = killed ] && { sleep 120; continue; }
      echo "$key.$t made no progress: line stopped" >> $D/$N.results; break
    fi
  done < /dev/null
  k=failure; [ $ok = 1 ] && k=result
  ttp progress report $k --key t772-$N-$key "$key ok=$ok arms left $(left $cells $mark), last job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT" || true
  [ $ok = 1 ] || FAIL=$((FAIL + 1))
done < "$PLAN"
