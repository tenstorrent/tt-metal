#!/bin/bash
# wake1487.sh: retry_when of task 1487's waits after run 5583. Reads only. Exit 0 when step1487.sh has a step to do:
# GitHub answers from blx04 and the next push is not started, or the push that was started has ended (landed or not);
# else 1 with one fixed line per wait.
D=$(cd "$(dirname "$0")" && pwd); TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
for N in 1 2; do
  grep -q '^obligation ' $D/notes$N.sent 2>/dev/null && continue
  if [ ! -s $D/push$N.marker ]; then
    bash $D/gh1487.sh >/dev/null && { echo "task 1487: GitHub answers from blx04 and push $N is not started"; exit 0; }
    echo "task 1487: waiting on GitHub from blx04 for push $N"; exit 1
  fi
  $TTP push --result "$(cat $D/push$N.marker)" >/dev/null 2>&1 && { echo "task 1487: push $N ended"; exit 0; }
  echo "task 1487: waiting on push $N to ltx-rt"; exit 1
done
echo "task 1487: both pushes landed and their notes are sent"; exit 0
