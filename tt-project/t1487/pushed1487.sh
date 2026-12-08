#!/bin/bash
# pushed1487.sh 1|2: retry_when of the wait on the push that push1487.sh started. Reads only.
# Exit 1 while no push was started or it still runs; else the exit of `ttp push --result` (0 once it ended).
M=$(cd "$(dirname "$0")" && pwd)/push$1.marker
[ -s "$M" ] || { echo "task 1487: push $1 to ltx-rt has not been started"; exit 1; }
exec /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp push --result "$(cat "$M")"
