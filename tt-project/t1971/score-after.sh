#!/bin/bash
# score-after.sh <rc file of the scoring run before> <list>: starts the next CPU rescore list through
# fasth3-score once the run before has ended (one list at a time on the scoring host). Clips the list
# shares with the run before are skipped when they are already scored.
rc=$1; list=$2
while [ ! -e "$rc" ]; do sleep 30; done
echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST the run before ended rc=$(cat "$rc" 2> /dev/null): starting $list"
exec /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-score --list "$list"
