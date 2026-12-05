#!/bin/bash
# push-probe.sh: retry_when of task #1327's second wait, the push land-default.sh started. Reads only.
# Exit 1 while no push was started or it still runs; else the exit of `ttp push --result`.
M=/home/smarton/fasth3/data/t1327/land/push.marker
[ -s "$M" ] || { echo "task 1327: the push to ltx-rt has not been started"; exit 1; }
exec /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp push --result "$(cat "$M")"
