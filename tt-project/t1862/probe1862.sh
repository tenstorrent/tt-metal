#!/bin/bash
# probe1862.sh: the wait before task 1862's landing step (push1862.sh). Read-only.
# Exit 0 once a spill host takes checks, once both stage refreshes of run 7267 ended without a fresh stage (start them
# again), or after 03:45 PST 12-14 (look again); exit 1 while none of these.
ROOT=/home/smarton/fasth3/tt-metal
R=$ROOT/tt-project/state/runs/7267
[ -e /home/smarton/fasth3/data/flash-ref-overhead/jobs/t1862-push.marker ] && { echo "probe1862: the push has started"; exit 0; }
for h in yyz2-d30u08 yyz2-c21u08; do
  if timeout 25 "$ROOT/tt-project/harness/bin/fasth3-checks-spill-pre" "$h" > /dev/null 2>&1; then
    echo "probe1862: $h takes checks"; exit 0
  fi
done
if [ -e "$R/t1862-stage-d30.rc" ] && [ -e "$R/t1862-stage-c21b.rc" ]; then
  [ "$(cat "$R/t1862-stage-d30.rc")" = 0 ] || [ "$(cat "$R/t1862-stage-c21b.rc")" = 0 ] || {
    echo "probe1862: both stage refreshes ended without a fresh stage"; exit 0; }
fi
[ "$(date +%s)" -ge 1797248700 ] && { echo "probe1862: no spill host took checks by 03:45 PST"; exit 0; }
echo "probe1862: waiting for a spill host (yyz2-d30u08 or yyz2-c21u08) to take checks"
exit 1
