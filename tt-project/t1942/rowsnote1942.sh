#!/bin/bash
# Task 1942: bash rowsnote1942.sh <rc file of the detached timing step> '<job folder, or a pattern of them>'
# Waits for the step's end, then writes the timing table (time1942.py) of each job folder the argument names and posts
# its ROWS note the minute the rows exist; the pattern <data>/out/<label>-j* takes every job of that chain step.
# A model-free step: the read of the rows follows in the task's next run.
RC=${1:?rc file}; PAT=${2:?job folder or pattern}; Q=/home/smarton/fasth3/data/t1942; K=$Q/job
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
while [ ! -e "$RC" ]; do sleep 20; done
n=0; bad=0
for J in $PAT; do
  [ -d "$J" ] || continue
  n=$((n + 1)); O=$Q/rows-$(basename "$J")
  if nice -n 19 $PY $K/time1942.py "$J" $O > $O.log 2>&1; then $TTP note "$(cat $O/note.txt)"; else bad=1; fi
done
if [ $n = 0 ] || [ $bad = 1 ]; then
  $TTP note "t1942 timing: the step ended with exit $(cat "$RC"), a table is missing (job folders: $PAT, logs $Q/rows-*.log); the read follows"
  exit 1
fi
