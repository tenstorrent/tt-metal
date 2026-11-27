#!/bin/bash
# t774 chain on blx04: one broker job at a time for each line of a plan file, resubmitted while the line's done
# marker is missing and jobs still make progress; stops at the first line that fails. Relaunch unchanged after a
# reboot: chainlib adopts jobs already submitted. From t769's chain769.sh.
# Usage: chain774.sh <plan>    plan lines: <key> <run774.sh arguments...>
set -eo pipefail
PLAN=${1:?plan}; N=$(basename "$PLAN" .plan)
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t774
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
mkdir -p $R; M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=
# a refused submit (other FastH3 work goes first) is retried every 60 s, on top of submit774.sh's own 90 s look
CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60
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
marker() { case $2 in pick) echo $R/pick_f$3/complete;; arm) echo $R/out_${3}_f$4/complete_$5;; esac; }
progress() {  # a missing file or folder counts 0 (and must not trip pipefail)
  case $2 in pick) { ls $R/pick_f$3/*.json 2>/dev/null || true; } | wc -l;;
    arm) { ls $R/out_${3}_f$4/gen_*.json 2>/dev/null || true; } | wc -l;; esac
}
while read -r key args; do
  case "$key" in ''|\#*) continue;; esac
  spec=$D/spec-$N-$key.txt; ok=0; idle=0; m=$(marker $args)
  for t in 1 2 3 4 5 6 7 8; do
    [ ! -e "$m" ] || { ok=1; break; }
    before=$(progress $args)
    printf 'ID=t774-%s\nTASK=t774\nCONFIG=t774-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run774.sh %s\n' \
      "$key" "$key" $R /home/smarton/fasth3/tt-metal/tt-project/t636/env636.yaml $D "$args" > $spec
    rc=0; chain_job $key.$t $D/submit774.sh $spec < /dev/null || rc=$?
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID"); then
      printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$key" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t774-safety "device fault after our job $CHAIN_JOB_ID ($key): stopped, no retry" || true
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
  ttp progress report $k --key t774-$N-$key "$key ok=$ok last job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT progress=$(progress $args)" || true
  [ $ok = 1 ] || { FAIL=1; echo "$key failed: the chain stops here" >> $D/$N.results; exit 0; }
done < "$PLAN"
