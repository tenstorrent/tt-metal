#!/bin/bash
# t650 copy of t634 (from t554)/blx04-submit.sh (adds --preemptable). Submit one spec (blx03-runner format: ID/TASK/TIMEOUT/WORKDIR/ENV/CMD/NEEDS) as a blx04 (g15blx04) broker job, run on
# blx04 itself. Refuses while device work is stopped (user #360: no state/user-backup-done), unless fasth3-box-health
# blx04 passes, while another FastH3 job is running or queued there, or when device-lint refuses.
# Usage: blx04-submit.sh <spec>. Prints 'job=<id>' (chain_job reads it).
set -eo pipefail
S=${1:?spec}; P=/home/smarton/fasth3/tt-metal/tt-project; R=$P/harness
get() { sed -n "s/^$1=//p" "$S" | head -1; }
WD=$(get WORKDIR); ENV=$(get ENV); TO=$(get TIMEOUT); CMD=$(get CMD); NEEDS=$(get NEEDS); TASK=$(get TASK)
# -t stays within lint.sh's 600 s cap; --preemptable lets a job run past it while no other job waits (run645.sh e2e budget 1785 s).
[ "$TO" -le 1800 ] || { echo "TIMEOUT $TO over 1800"; exit 2; }
[ "$TO" -le 600 ] || export LINT_CAP=$TO  # e2e jobs reserve up to 1800 s so a waiting preemptable job cannot cut them at ~666 s (jobs 467, 475)
[ -e $P/state/user-backup-done ] || { echo "device work stopped (user #360): no state/user-backup-done"; exit 75; }
# t650: no TTP_NO_DEVICE refusal. Task #650 was queued without a device resource, but its spec orders these blx04
# broker jobs (user #583/#576 exception). Device access still goes only through `ttp lock blx04-device` (refused on a
# held or paused device) and the broker below.
$R/bin/fasth3-box-health blx04
if tt-device-mcp status 2>&1 | sed -n '/^RUNNING/,/^RECENT/p' | grep -q 'fasth3/'; then
  echo "a FastH3 job is already running or queued on blx04"; exit 75
fi
$R/templates/device-lint.sh g15blx04 --workdir "$WD" --env "$ENV" --timeout "$TO" --needs "$NEEDS" "$TASK" $CMD
out=$(cd "$WD" && ttp lock blx04-device -- tt-device-mcp run-bg --preemptable "$CMD" -w "$WD" -e "$ENV" -t "$TO" 2>&1)
echo "$out"
id=$(echo "$out" | grep -oE 'Job [0-9]+' | head -1 | tr -dc 0-9)
[ -n "$id" ] || exit 1
echo "job=$id"
