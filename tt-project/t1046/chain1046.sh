#!/bin/bash
# t1046 chain on blx04: one broker job at a time for each line of a plan file, resubmitted while the line's
# `complete` marker is missing and jobs still make progress; stops at the first line that fails. Relaunch unchanged
# after a reboot: chainlib adopts jobs already submitted. From t927's chain927.sh.
# Usage: chain1046.sh <plan>    plan lines: <key> <run1046.sh arguments: tree name frames pairs arms [cases [warm rungs]]>
# Launch: ttp detach chain1046 --idle-ok "waits on the blx04 broker" -- bash <this folder>/chain1046.sh <plan>
set -eo pipefail
PLAN=${1:?plan}; N=$(basename "$PLAN" .plan)
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t927
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
mkdir -p $R; M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=
# a refused submit (users and other FastH3 work go first) is retried every 60 s
CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
device_fault_after() {
  local id=$1 L; sleep 120
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  tt-device-mcp status 30 2>&1 | sed -n '/^RECENT/,$p' | awk -v id="$id" '$3 ~ /^[0-9]+$/ && $3+0 > id+0 && $3+0 < id+500' \
    | grep -iE 'power-cycle|fell off' && return 0
  return 1
}
# <tree> <name> <frames> ...: the line's done marker, and a number that grows as its jobs get work done
marker() { echo $R/out_${2}_f$3/complete; }
progress() { { ls $R/out_${2}_f$3/gen_*.json 2>/dev/null || true; } | wc -l; }  # a missing folder counts 0
while read -r key args; do
  case "$key" in ''|\#*) continue;; esac
  spec=$D/spec-$N-$key.txt; ok=0; idle=0; m=$(marker $args)
  for t in $(seq 1 ${T1046_TRIES:-12}); do  # a 10 s job yields 2 pairs (4 clips)
    [ ! -e "$m" ] || { ok=1; break; }
    # sulphur's blx04 window (its hold_window.sh, on the user's word) cancels our queued jobs: wait it out, 3 h at most
    for w in $(seq 180); do  # (no pipe into grep -q: under pipefail its early exit reads as "no window")
      a=$(ttp machines activity blx04 2> /dev/null) || true
      grep -q 'live job: .*hold_window\.sh' <<< "$a" || break; sleep 60
    done
    before=$(progress $args)
    printf 'ID=t1046-%s\nTASK=t1046\nCONFIG=t1046-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1046.sh %s\n' \
      "$key" "$key" $R /home/smarton/fasth3/tt-metal/tt-project/t636/env636.yaml $D "$args" > $spec
    rc=0; chain_job $key.$t $D/../t927/blx04-submit.sh $spec < /dev/null || rc=$?
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID"); then
      printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$key" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t1046-safety "device fault after our job $CHAIN_JOB_ID ($key): stopped, no retry" || true
      FAIL=99; exit 0
    fi
    echo "$key.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc progress=$before->$(progress $args)" >> $D/$N.results
    [ -n "$CHAIN_JOB_ID" ] || break
    [ "$(progress $args)" = "$before" ] || ttp progress report result --key t1046-$N-$key.$t "$key job $CHAIN_JOB_ID: $(progress $args) clips in out_${args%% *}" || true
    [ ! -e "$m" ] || { ok=1; break; }
    # a job cancelled while it was queued (the window opened after the submit) ran nothing: not a no-progress job
    L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2> /dev/null | head -1) || true
    if [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then continue; fi
    # a first job on a cold kernel cache may only compile: one job without progress is allowed, not two in a row
    if [ "$(progress $args)" = "$before" ]; then idle=$((idle + 1)); else idle=0; fi
    [ $idle -lt 2 ] || { echo "$key.$t: two jobs in a row made no progress" >> $D/$N.results; break; }
  done < /dev/null
  k=failure; [ $ok = 1 ] && k=result
  ttp progress report $k --key t1046-$N-$key "$key ok=$ok last job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT progress=$(progress $args)" || true
  [ $ok = 1 ] || { FAIL=1; echo "$key failed: the chain stops here" >> $D/$N.results; exit 0; }
done < "$PLAN"
