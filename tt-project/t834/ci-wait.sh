#!/bin/bash
# t834 second-stage retry_when. Waits for the CI runs dispatch.sh started on the PR branch's head:
# gives GitHub 3 minutes to list them, then hands over to `ttp ci` (exit 0 once every run ended,
# whatever the outcome, or a job hangs; 75 while its read is queued for the workstation).
set -u
ROOT=/home/smarton/fasth3/tt-metal
TTP=$ROOT/tt-project/harness/bin/ttp
STATE=$ROOT/tt-project/t834/dispatch.state
n=$(grep -c ' ok ' "$STATE" 2>/dev/null); n=${n:-0}
if [ "$n" -lt 3 ]; then echo "t834: CI not dispatched yet ($n of 3 runs accepted)"; exit 1; fi
last=$(awk '{print $3}' "$STATE" | sort -n | tail -1)
if [ $(( $(date +%s) - last )) -lt 180 ]; then
  echo "t834: CI runs dispatched under 3 min ago; waiting for GitHub to list them"; exit 1
fi
exec "$TTP" ci --repo tenstorrent/tt-metal --branch ttp/t711-draft-pr-to-tt-metal-main-h3-denoise-pre
