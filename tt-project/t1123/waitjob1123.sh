#!/bin/bash
# waitjob1123.sh <deadline epoch> <waitlook1123.sh args...>   (run detached: ttp detach ... --idle-ok; model-free, read only)
# Runs waitlook1123.sh once a minute and exits 0 the minute it passes (the look of the row is made or skipped, the
# follower ended, or the sequence went silent for 30 minutes), or at the deadline. Prints a line every 10 minutes so
# the daemon's wake gate sees a live job (its rule holds the wake while this job runs and its log advances; the
# probe's own changing text made the gate ask a model, whose timeout woke the task for nothing in runs 4351, 4356).
set -u
D=$(cd "$(dirname "$0")" && pwd); end=${1:?deadline epoch}; shift
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
n=0
while :; do
  out=$(bash $D/waitlook1123.sh "$@"); rc=$?
  [ $rc -ne 0 ] || { echo "$(now) the wait is over: $out"; exit 0; }
  [ "$(date +%s)" -lt "$end" ] || { echo "$(now) deadline reached, still: $out"; exit 0; }
  [ $((n % 10)) -ne 0 ] || echo "$(now) $out"
  n=$((n + 1)); sleep 60
done
