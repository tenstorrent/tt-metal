#!/bin/bash
# t767 chain on blx04: one broker job at a time for each line of a plan file, resubmitted while its timing cases are
# not all in results.jsonl. Relaunch unchanged after a reboot: chainlib adopts jobs already submitted.
# Usage: chain767.sh <plan>    plan lines: <key> <snapshot> <rows> <cases> [tag]  |  <key> <snapshot> pytest <tag> <args...>
set -eo pipefail
PLAN=${1:?plan}; N=$(basename "$PLAN" .plan)
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t767
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=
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
# timing cases of a plan line that results.jsonl does not hold yet
left() {
  python3 - "$R/out_${1}_${4:-r$2}/results.jsonl" "$2" "$3" <<'PY'
import json, os, sys
path, rows, cases = sys.argv[1:]
done = {json.loads(l)["case"] for l in open(path) if l.strip()} if os.path.exists(path) else set()
print(",".join(c for c in cases.split(",") if f"{rows.split(':')[0]}/{c}" not in done))
PY
}
# #764's chain goes first on blx04 (coordinator, 2026-11-26): while its newest cell is pending or refused, hold our
# next submit, at most 12 min.
wait764() {
  local f i
  for i in $(seq 72); do
    for f in /home/smarton/fasth3/tt-metal/tt-project/t764/chain764*.state; do
      pgrep -f "t764/$(basename $f .state).sh" >/dev/null || continue  # a dead chain submits nothing
      case "$(tail -1 "$f" 2>/dev/null | cut -f2)" in pending|refused) sleep 10; continue 2;; esac
    done
    return 0
  done
}
while read -r key snap rows rest; do
  case "$key" in ''|\#*) continue;; esac
  spec=$D/spec-$N-$key.txt; ok=0
  for t in 1 2 3 4 5 6; do
    if [ "$rows" = pytest ]; then cmd="$snap pytest $rest"; [ $t -le 2 ] || break
    else set -- $rest; l=$(left $snap $rows $1 $2); [ -n "$l" ] || { ok=1; break; }; cmd="$snap $rows $l ${2:-r$rows}"; fi
    printf 'ID=t767-%s\nTASK=t767\nCONFIG=t767-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run767.sh %s\n' \
      "$key" "$key" $R /home/smarton/fasth3/tt-metal/tt-project/t636/env636.yaml $D "$cmd" > $spec
    wait764
    rc=0; chain_job $key.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID"); then
      printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$key" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t767-safety "device fault after our job $CHAIN_JOB_ID ($key): stopped, no retry" || true
      FAIL=99; exit 0
    fi
    echo "$key.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc" >> $D/$N.results
    [ -n "$CHAIN_JOB_ID" ] || break
    if [ "$rows" = pytest ]; then [ $rc = 0 ] && { ok=1; break; }; continue; fi
    set -- $rest; n=$(left $snap $rows $1 $2)
    [ -n "$n" ] || { ok=1; break; }
    [ "$n" != "$l" ] || { echo "$key.$t made no progress: left $n" >> $D/$N.results; break; }
  done < /dev/null
  k=failure; [ $ok = 1 ] && k=result
  ttp progress report $k --key t767-$N-$key "$key ok=$ok last job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT" || true
  [ $ok = 1 ] || FAIL=$((FAIL + 1))
done < "$PLAN"
