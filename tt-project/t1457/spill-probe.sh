#!/bin/bash
# t1457: retry_when of the wait for task 1476's proof that push checks run on yyz2-d26u02. Reads only.
# Exit 0 once the proof file is there, or at the deadline (11:32 EST 12-08) so a model run judges; else 1.
P=/home/smarton/fasth3/data/t1476/spill-proved
[ -e "$P" ] && { echo "task 1457: $P is there"; exit 0; }
[ "$(date +%s)" -ge 1796747567 ] && { echo "task 1457: $P not there by the deadline"; exit 0; }
echo "task 1457: waiting for $P (task 1476)"; exit 1
