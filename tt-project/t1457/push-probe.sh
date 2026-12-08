#!/bin/bash
# t1457: retry_when of the wait on the push that push.sh started. Reads only.
# Exit 1 while no push was started or it still runs; else the exit of `ttp push --result` (0 once it ended).
M=/home/smarton/fasth3/data/t1457/push.marker
[ -s "$M" ] || { echo "task 1457: the push to ltx-rt has not been started"; exit 1; }
exec /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp push --result "$(cat "$M")"
