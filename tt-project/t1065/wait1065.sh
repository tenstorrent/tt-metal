#!/bin/bash
# t1065 hand-off probe (read-only): exit 0 once the chain has ended (<name>.done exists), 1 while it runs.
D=$(cd "$(dirname "$0")" && pwd); N=${1:-chain1065}
if [ -e "$D/$N.done" ]; then echo "t1065: $N ended with code $(cat "$D/$N.done"); last: $(tail -1 "$D/$N.results" 2>/dev/null | cut -c1-200)"; exit 0; fi
echo "t1065: waits on $N (blx04 broker jobs); last: $(tail -1 "$D/$N.results" 2>/dev/null | cut -c1-200)"; exit 1
