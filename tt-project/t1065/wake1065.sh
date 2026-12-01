#!/bin/bash
# t1065 hand-off probe (read-only): exit 0 once there is something to read: the label's clips are all on disk
# (<label> done), the chain ended, or a job failed (off-<label>, safety_stop). 1 while the label's job waits or runs.
#   wake1065.sh <label> [chain name]
D=$(cd "$(dirname "$0")" && pwd); L=${1:?label}; N=${2:-chain1065}; O=/home/smarton/fasth3/data/t1065/out/9cf21b09f31b-$L
last=$(tail -1 "$D/$N.results" 2>/dev/null | cut -c1-200)
if [ -e "$O/done" ]; then echo "t1065: $L clips are all on disk; last: $last"; exit 0; fi
if [ -e "$D/$N.done" ]; then echo "t1065: $N ended with code $(cat "$D/$N.done"), $L not complete; last: $last"; exit 0; fi
for f in "$D/$N".off-* "$D/$N.safety_stop"; do [ -e "$f" ] && { echo "t1065: $(basename "$f"): $(head -1 "$f" | cut -c1-200)"; exit 0; }; done
echo "t1065: waits on the $L job of $N (blx04 broker); last: ${last:-no job has ended yet}"; exit 1
