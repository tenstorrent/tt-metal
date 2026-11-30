#!/bin/bash
# t1048 hand-off probe for the Turbo 6 chain (read-only). Exit 0 once chain1048t6 has ended, or its rows were scored
# 40 min ago (the rest, web rows, background and VBench, is then read as it stands), or it is past 10:30 PST 11-30.
D=$(cd "$(dirname "$0")" && pwd); N=chain1048t6; NOW=$(date +%s)
if [ -e "$D/$N.done" ]; then echo "t1048: $N ended with code $(cat "$D/$N.done")"; exit 0; fi
if [ -e "$D/$N.scored" ] && [ $((NOW - $(stat -c %Y "$D/$N.scored"))) -ge 2400 ]; then echo "t1048: $N scored its rows over 40 min ago and still runs"; exit 0; fi
if [ "$NOW" -ge 1796063400 ]; then echo "t1048: $N not ended by 10:30 PST"; exit 0; fi
echo "t1048: waits on $N (blx04 broker job 648, then scoring); last: $(tail -1 "$D/$N.results" 2>/dev/null | cut -c1-200)"; exit 1
