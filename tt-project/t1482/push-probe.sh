#!/bin/bash
# t1482: retry_when of the wait on the push that push.sh started. Exit 1 while it runs or was never started,
# else what `ttp push --result` says (0 once it finished or died).
M=/home/smarton/fasth3/data/t1482/push.marker
[ -s "$M" ] || { echo "task 1482: the push to ltx-rt has not been started"; exit 1; }
exec /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp push --result "$(cat "$M")"
