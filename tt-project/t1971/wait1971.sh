#!/bin/bash
# Task 1971: the lane chain, started again every 5 min for up to 3 h while it ends with 75 (nothing sent: the box's
# room is under the start guard, a HOLD file, a broker hold). A try that has a broker record is adopted by its tag,
# so a new launch sends nothing twice. Any other exit code of the chain ends this script with it.
#   wait1971.sh <job:tries> ...
cd /home/smarton/fasth3/tt-metal || exit 2
end=$(($(date +%s) + 10800))
while :; do
  bash tt-project/t1971/chain1971-box.sh "$@"; rc=$?
  [ $rc = 75 ] || exit $rc
  [ "$(date +%s)" -lt $end ] || exit 75
  sleep 300
done
