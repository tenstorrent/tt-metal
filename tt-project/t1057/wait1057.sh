#!/bin/bash
# t1057 hand-off probe (read-only): exit 0 once the chain has ended (chain1057.done exists), 1 while it runs.
D=$(cd "$(dirname "$0")" && pwd); N=${1:-chain1057}
if [ -e "$D/$N.done" ]; then echo "t1057: $N ended with code $(cat "$D/$N.done"); labels: $(tr '\n' ' ' < "$D/$N.labels" 2>/dev/null)"; exit 0; fi
echo "t1057: waits on $N (blx04 broker jobs, then scoring); last: $(tail -1 "$D/$N.results" 2>/dev/null | cut -c1-200)"; exit 1
