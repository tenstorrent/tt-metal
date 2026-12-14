#!/bin/bash
# retry_when of task 1854: exit 0 once the detached chain drive1854 of run 7259 ended (whatever its result, also when
# it is gone without an rc), 1 while it runs.
D=/home/smarton/fasth3/tt-metal/tt-project/state/runs/7259
[ -s "$D/drive1854.rc" ] && exit 0
p=$(cat "$D/drive1854.started" 2>/dev/null)
[ -n "$p" ] && [ -d "/proc/$p" ] || exit 0
echo "t1854: waiting on the removal chain drive1854 (copy-mid, sha256 check, removals on yyz2-d35u02)"; exit 1
