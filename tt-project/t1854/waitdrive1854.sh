#!/bin/bash
# retry_when of task 1854: exit 0 once the detached chain drive1854 of run 7259 ended (whatever its result), 1 while it runs.
RC=/home/smarton/fasth3/tt-metal/tt-project/state/runs/7259/drive1854.rc
[ -s "$RC" ] && exit 0
/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check "$RC" > /dev/null 2>&1; c=$?
[ "$c" = 1 ] || exit 0
echo "t1854: waiting on the removal chain drive1854 (copy-mid, sha256 check, removals on yyz2-d35u02)"; exit 1
