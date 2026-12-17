#!/bin/bash
# retry_when of task 2063's scoring wait: exit 0 once the three detached list calls of run 8391 have ended
# (whatever their outcome), 1 while one still runs. Read-only; prints the same line while it waits.
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/8391
for n in 1 2 3; do
  [ -e "$R/t2063-vb$n.rc" ] || { echo "t2063: CPU scoring of the 12 single clips still runs"; exit 1; }
done
echo "t2063: the three scoring calls ended: $(grep -l '^VB ' /home/smarton/fasth3/data/t2062/score/j1-*.log 2> /dev/null | wc -l) of 12 rows have a VB line"
exit 0
