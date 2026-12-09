#!/bin/bash
# probe1586.sh: retry_when of task 1586's wait. Exit 0 once the chain has ended (its detach check) or the clock has
# passed 02:15 EST 12-09 (the ROWS are due in the chat by 02:45 EST); 1 while neither. Read-only.
C=/home/smarton/fasth3/tt-metal/tt-project/state/runs/6026/chain1586.rc
[ "$(date +%s)" -lt 1796800500 ] || { echo "task 1586: 02:15 EST passed, the rows so far are written up"; exit 0; }
out=$(/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check $C 2>&1); rc=$?
[ $rc != 0 ] || { echo "task 1586: $out"; exit 0; }
[ $rc = 1 ] || { echo "task 1586: the chain's check answered rc $rc: $(echo "$out" | head -1 | cut -c1-120)"; exit $rc; }
echo "task 1586: waiting on chain1586 (blx04 broker jobs of the split) or 02:15 EST"; exit 1
