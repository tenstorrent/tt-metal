#!/bin/bash
# Submit one t288/t330 spec (blx03-runner format) as a blx01 broker job, from g15blx02: refuses unless the
# broker is healthy, no other smarton job is running or queued there, and device-lint passes.
# Usage: blx01-submit.sh <spec>. Prints the job id and a retry_when that exits 0 once the job has ended.
set -eo pipefail
S=${1:?spec}; R=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)/tt-project/harness
get() { sed -n "s/^$1=//p" "$S" | head -1; }
WD=$(get WORKDIR); ENV=$(get ENV); TO=$(get TIMEOUT); CMD=$(get CMD); NEEDS=$(get NEEDS); TASK=$(get TASK)
[ "$TO" -le 600 ] || { echo "TIMEOUT $TO over 600"; exit 2; }
$R/bin/fasth3-box-health blx01
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 g15blx01"
if $SSH "tt-device-mcp status 2>&1 | sed -n '/^RUNNING/,/^RECENT/p'" | grep -q smarton; then
  echo "a smarton job is already running or queued on blx01"; exit 75
fi
$R/templates/device-lint.sh g15blx01 --workdir "$WD" --env "$ENV" --timeout "$TO" --needs "$NEEDS" "$TASK" $CMD
out=$(ttp lock blx01-device -- $SSH "cd $WD && tt-device-mcp run-bg $(printf %q "$CMD") -w $WD -e $ENV -t $TO" 2>&1)
echo "$out"
id=$(echo "$out" | grep -oE 'Job [0-9]+' | head -1 | tr -dc 0-9)
[ -n "$id" ] || exit 1
echo "job=$id"
echo "retry_when: ssh -o BatchMode=yes -o ConnectTimeout=20 g15blx01 'tt-device-mcp status -j $id | grep -q ^Status: && ! tt-device-mcp status -j $id | grep -qiE \"^Status: +(running|queued|pending)\"'"
