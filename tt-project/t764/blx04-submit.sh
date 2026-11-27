#!/bin/bash
# t764 copy of t648 (from t647, t645, t634, t554)/blx04-submit.sh (normal jobs, -t <= 1500). Submit one spec (blx03-runner format: ID/TASK/TIMEOUT/WORKDIR/ENV/CMD/NEEDS) as a blx04 (g15blx04) broker job, run on
# blx04 itself. Refuses while device work is stopped (user #360: no state/user-backup-done), unless fasth3-box-health
# blx04 passes, while another FastH3 job is running or queued there, or when device-lint refuses.
# Usage: blx04-submit.sh <spec>. Prints 'job=<id>' (chain_job reads it).
set -eo pipefail
S=${1:?spec}; P=/home/smarton/fasth3/tt-metal/tt-project; R=$P/harness
get() { sed -n "s/^$1=//p" "$S" | head -1; }
WD=$(get WORKDIR); ENV=$(get ENV); TO=$(get TIMEOUT); CMD=$(get CMD); NEEDS=$(get NEEDS); TASK=$(get TASK)
# Normal (not preemptable) jobs, -t at most 1500 s: the broker kills any job at MAX_TIMEOUT_SEC 1500 s, and two of ours
# killed there mid-run (637, 649) left the device busy; after 649 chip 13 was lost and blx04 power-cycled (2026-11-13).
# run648.sh's own budget (1380 s) ends pytest first; each split job is sized to end under ~1200 s.
[ "$TO" -le 1500 ] || { echo "TIMEOUT $TO over the broker limit 1500"; exit 2; }
[ "$TO" -le 600 ] || export LINT_CAP=$TO  # device-lint caps -t at 600 s unless LINT_CAP is raised
[ -e $P/state/user-backup-done ] || { echo "device work stopped (user #360): no state/user-backup-done"; exit 75; }
[ "${TTP_NO_DEVICE:-0}" != 1 ] || { echo "TTP_NO_DEVICE=1: this task holds no device"; exit 75; }
$R/bin/fasth3-box-health blx04
if tt-device-mcp status 2>&1 | sed -n '/^RUNNING/,/^RECENT/p' | grep -q 'fasth3/'; then
  echo "a FastH3 job is already running or queued on blx04"; exit 75
fi
$R/templates/device-lint.sh g15blx04 --workdir "$WD" --env "$ENV" --timeout "$TO" --needs "$NEEDS" "$TASK" $CMD
out=$(cd "$WD" && ttp lock blx04-device -- tt-device-mcp run-bg "$CMD" -w "$WD" -e "$ENV" -t "$TO" 2>&1)
echo "$out"
id=$(echo "$out" | grep -oE 'Job [0-9]+' | head -1 | tr -dc 0-9)
[ -n "$id" ] || exit 1
echo "job=$id"
