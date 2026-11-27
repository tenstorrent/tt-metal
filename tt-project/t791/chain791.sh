#!/bin/bash
# t791 chain on blx04: one broker job at a time for each line of a plan file, resubmitted while the line's done
# marker is missing and jobs still make progress. Relaunch unchanged after a reboot: chainlib adopts jobs already
# submitted. Usage: chain791.sh <plan>    plan lines: <key> <run791.sh arguments...>
set -eo pipefail
PLAN=${1:?plan}; N=$(basename "$PLAN" .plan)
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t791
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=
# a refused submit is retried every 30 s (coordinator: every 30-60 s), for up to 8 h of refusals
CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=30
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
device_fault_after() {
  local id=$1 L; sleep 120
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  tt-device-mcp status 30 2>&1 | sed -n '/^RECENT/,$p' | awk -v id="$id" '$3 ~ /^[0-9]+$/ && $3+0 > id+0' \
    | grep -iE 'power-cycle|fell off' && return 0
  return 1
}
# <snap> <mode> <args...>: the line's done marker, and a number that grows as its jobs get work done
marker() {
  case $2 in ops) echo $R/ops_$1/${3}_$4/ops.complete;;
    profile) echo $R/prof_$1/${3}_${4}_$(echo "${5:-table}" | tr ',:' '__')/ops.complete;; arm) echo $R/out_${3}_f$4/complete_$5;;
    diag) echo $R/out_${3}_f${4}_diag/complete;; esac
}
progress() {  # a missing file or folder counts 0 (and must not trip pipefail)
  case $2 in ops) { cat $R/ops_$1/${3}_$4/ops_${3}_$4.jsonl 2>/dev/null || true; } | wc -l;;
    profile) { ls $R/prof_$1/${3}_${4}_$(echo "${5:-table}" | tr ',:' '__')/zones.json 2>/dev/null || true; } | wc -l;;
    arm) { ls $R/out_${3}_f$4/gen_*.json 2>/dev/null || true; } | wc -l;;
    diag) { ls $R/out_${3}_f${4}_diag/diag.json 2>/dev/null || true; } | wc -l;; esac
}
while read -r key args; do
  case "$key" in ''|\#*) continue;; esac
  spec=$D/spec-$N-$key.txt; ok=0; idle=0; m=$(marker $args)
  for t in 1 2 3 4 5 6 7 8; do
    [ ! -e "$m" ] || { ok=1; break; }
    before=$(progress $args)
    printf 'ID=t791-%s\nTASK=t791\nCONFIG=t791-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run791.sh %s\n' \
      "$key" "$key" $R /home/smarton/fasth3/tt-metal/tt-project/t636/env636.yaml $D "$args" > $spec
    rc=0; chain_job $key.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID"); then
      printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$key" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t791-safety "device fault after our job $CHAIN_JOB_ID ($key): stopped, no retry" || true
      FAIL=99; exit 0
    fi
    echo "$key.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc progress=$before->$(progress $args)" >> $D/$N.results
    [ -n "$CHAIN_JOB_ID" ] || break
    [ ! -e "$m" ] || { ok=1; break; }
    # a first job on a cold kernel cache may only compile: one job without progress is allowed, not two in a row
    if [ "$(progress $args)" = "$before" ]; then idle=$((idle + 1)); else idle=0; fi
    [ $idle -lt 2 ] || { echo "$key.$t: two jobs in a row made no progress" >> $D/$N.results; break; }
  done < /dev/null
  k=failure; [ $ok = 1 ] && k=result
  ttp progress report $k --key t791-$N-$key "$key ok=$ok last job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT progress=$(progress $args)" || true
  [ $ok = 1 ] || FAIL=$((FAIL + 1))
done < "$PLAN"
