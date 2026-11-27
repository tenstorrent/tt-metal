#!/bin/bash
# t813 copy of t792/blx04-submit.sh (preemptable jobs), without its TTP_NO_DEVICE refusal: coordinator steer 3077.3
# orders this review to run one blx04 broker job, and the broker is the allowed route. Submit one spec
# (blx03-runner format: ID/TASK/TIMEOUT/WORKDIR/ENV/CMD/NEEDS) as a blx04 (g15blx04) broker job, run on blx04 itself.
# Refuses while device work is stopped (user #360: no state/user-backup-done), unless fasth3-box-health blx04 passes,
# while a live stream holds the box, while another FastH3 job is running or queued there, or when device-lint refuses.
# Usage: blx04-submit.sh <spec>. Prints 'job=<id>' (chain_job reads it).
set -eo pipefail
S=${1:?spec}; P=/home/smarton/fasth3/tt-metal/tt-project; R=$P/harness
get() { sed -n "s/^$1=//p" "$S" | head -1; }
WD=$(get WORKDIR); ENV=$(get ENV); TO=$(get TIMEOUT); CMD=$(get CMD); NEEDS=$(get NEEDS); TASK=$(get TASK)
# run813.sh ends every job itself before 600 s; the chain resubmits it after a preempt.
[ "$TO" -le 600 ] || { echo "TIMEOUT $TO over 600"; exit 2; }
[ -e $P/state/user-backup-done ] || { echo "device work stopped (user #360): no state/user-backup-done"; exit 75; }
$R/bin/fasth3-box-health blx04
ttp occupancy blx04 --step test >/dev/null || { echo "blx04 held by a live stream"; exit 75; }
if tt-device-mcp status 2>&1 | sed -n '/^RUNNING/,/^RECENT/p' | grep -q 'fasth3/'; then
  echo "a FastH3 job is already running or queued on blx04"; exit 75
fi
# disk: checked here, before the submit, so a full disk never costs the box a handover
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9); [ "$use" -le 93 ] || { echo "/home at ${use}%"; exit 75; }
gb=$(timeout 60 du -sxBG /home/smarton/fasth3/data 2>/dev/null | cut -f1 | tr -dc 0-9) || true
[ "${gb:-0}" -le 800 ] || { echo "~/fasth3/data ${gb}G"; exit 75; }
$R/templates/device-lint.sh g15blx04 --workdir "$WD" --env "$ENV" --timeout "$TO" ${NEEDS:+--needs "$NEEDS"} "$TASK" $CMD
out=$(cd "$WD" && ttp lock blx04-device -- tt-device-mcp run-bg "$CMD" -w "$WD" -e "$ENV" -t "$TO" --preemptable 2>&1)
echo "$out"
id=$(echo "$out" | grep -oE 'Job [0-9]+' | head -1 | tr -dc 0-9)
[ -n "$id" ] || exit 1
echo "job=$id"
