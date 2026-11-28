#!/bin/bash
# t990: score clips alone (bgstab.py --one: the clip's own static-background mask), one after another, 2 threads.
#   one990.sh <list file: one clip path a line>   rows are appended to data/t990/look/one.jsonl; a clip already there is skipped
P=/home/smarton/fasth3/tt-metal; O=/home/smarton/fasth3/data/t990/look/one.jsonl; V=/home/smarton/fasth3/private/background-stability/img
export OMP_NUM_THREADS=2
while read -r clip; do
  [ -n "$clip" ] || continue
  grep -qF "\"clip\": \"$clip\"" $O 2>/dev/null && continue
  [ -r "$clip" ] || { echo "missing $clip"; continue; }
  nice -n 19 taskset -c 16-23 $P/python_env/bin/python $P/tt-project/t990/bgstab.py --one "$clip" --out $O --viz $V > /dev/null || echo "failed $clip"
  echo "done: $clip"
done < "${1:?list}"
echo "one990 finished"
