#!/bin/bash
# Task 1936, retry_when of run 7688's hand-off (read only, model-free). Exit 0 once the wait is over: the blx04
# chain has ended, or it has begun to submit (the stream on blx04 ended: a ROWS note with the real time is owed), or
# the table has the first arm rows, or it is 14:55 PST 12-15 (the progress line of the order is due before
# 15:10 PST, the real time before 17:00 PST). Exit 1 while not, always with the same line.
Q=/home/smarton/fasth3/data/t1936
L=/home/smarton/fasth3/tt-metal/tt-project/state/runs/7679/chain1936
[ -e "$L.rc" ] && { echo "t1936: the blx04 chain has ended (rc $(cat "$L.rc"))"; exit 0; }
[ "$(wc -l < "$L.log" 2>/dev/null || echo 0)" -gt 1 ] && { echo "t1936: the blx04 chain has moved past its wait for the stream"; exit 0; }
grep -q '| seeds that meet each item (of ' "$Q/clips/table.txt" 2>/dev/null && { echo "t1936: the first rows are in the table"; exit 0; }
[ "$(date +%s)" -ge 1797375300 ] && { echo "t1936: 14:55 PST has passed with no box open: the progress line and the real time are owed"; exit 0; }
echo "t1936: waits on blx04 (chain1936, behind a user's stream) or on the serving project's answer about om-f3-gbh02"; exit 1
