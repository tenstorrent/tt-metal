#!/bin/bash
# Task 1936, retry_when of run 7679's hand-off (read only, model-free). Exit 0 once the wait is over: the chain has
# ended, or the table has the sampler arms on three seeds (the first rows), or it is 13:45 PST 12-15 (a time that
# slips must be said before 14:30 PST). Exit 1 while not, always with the same line.
Q=/home/smarton/fasth3/data/t1936
RC=/home/smarton/fasth3/tt-metal/tt-project/state/runs/7679/chain1936.rc
[ -e "$RC" ] && { echo "t1936: the chain has ended (rc $(cat "$RC"))"; exit 0; }
grep -q '^samp-lcm | seeds that meet each item (of 3)' "$Q/clips/table.txt" 2>/dev/null && { echo "t1936: the first rows are in the table"; exit 0; }
[ "$(date +%s)" -ge 1797371100 ] && { echo "t1936: 13:45 PST has passed with no first rows: a new time is owed before 14:30 PST"; exit 0; }
echo "t1936: waits on the blx04 broker (chain1936, behind a user's stream) and on the first rows of follow1936"; exit 1
