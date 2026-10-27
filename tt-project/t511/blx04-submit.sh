#!/bin/bash
# t511 copy of t554/blx04-submit.sh: the one-job guard counts only FastH3 jobs (/home/smarton/fasth3 paths), not other projects run as smarton.
# Submit one spec (blx03-runner format: ID/TASK/TIMEOUT/WORKDIR/ENV/CMD/NEEDS) as a blx04 (g15blx04) broker job, run on
# blx04 itself. Refuses while device work is stopped (user #360: no state/user-backup-done), unless fasth3-box-health
# blx04 passes, while another smarton job is running or queued there, or when device-lint refuses.
# Usage: blx04-submit.sh <spec>. Prints 'job=<id>' (chain_job reads it).
set -eo pipefail
S=${1:?spec}; P=/home/smarton/fasth3/tt-metal/tt-project; R=$P/harness
get() { sed -n "s/^$1=//p" "$S" | head -1; }
WD=$(get WORKDIR); ENV=$(get ENV); TO=$(get TIMEOUT); CMD=$(get CMD); NEEDS=$(get NEEDS); TASK=$(get TASK)
[ "$TO" -le 600 ] || { echo "TIMEOUT $TO over 600"; exit 2; }
[ -e $P/state/user-backup-done ] || { echo "device work stopped (user #360): no state/user-backup-done"; exit 75; }
[ "${TTP_NO_DEVICE:-0}" != 1 ] || { echo "TTP_NO_DEVICE set: this task holds no device"; exit 75; }
$R/bin/fasth3-box-health blx04
if tt-device-mcp status 2>&1 | sed -n '/^RUNNING/,/^RECENT/p' | grep -q '/home/smarton/fasth3'; then
  echo "a FastH3 job is already running or queued on blx04"; exit 75
fi
$R/templates/device-lint.sh g15blx04 --workdir "$WD" --env "$ENV" --timeout "$TO" --needs "$NEEDS" "$TASK" $CMD
out=$(cd "$WD" && ttp lock blx04-device -- tt-device-mcp run-bg "$CMD" -w "$WD" -e "$ENV" -t "$TO" 2>&1)
echo "$out"
id=$(echo "$out" | grep -oE 'Job [0-9]+' | head -1 | tr -dc 0-9)
[ -n "$id" ] || exit 1
echo "job=$id"
