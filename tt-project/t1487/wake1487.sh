#!/bin/bash
# wake1487.sh: retry_when of task 1487's waits after run 5583. Reads only. Exit 0 when step1487.sh has a step to do:
# GitHub answers from blx04 and the next push is not started, or the push that was started has ended (landed or not);
# else 1 with one fixed line per wait.
D=$(cd "$(dirname "$0")" && pwd); TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
for N in 1 2; do
  grep -q '^obligation ' $D/notes$N.sent 2>/dev/null && continue
  if [ -s $D/push$N.marker ]; then
    out=$($TTP push --result "$(cat $D/push$N.marker)" 2>&1) || { echo "task 1487: waiting on push $N to ltx-rt"; exit 1; }
    # a push that lost its 900 s turn on the push lock (exit 75) is started again by step1487.sh once the lock is free
    case "$out" in *"not pushed (exit 75)"*) ;; *) echo "task 1487: push $N ended"; exit 0;; esac
  fi
  $TTP push --free >/dev/null 2>&1 && bash $D/gh1487.sh >/dev/null && { echo "task 1487: GitHub answers from blx04, the push lock is free and push $N is not started"; exit 0; }
  echo "task 1487: waiting on push $N to ltx-rt"; exit 1
done
echo "task 1487: both pushes landed and their notes are sent"; exit 0
