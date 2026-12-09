#!/bin/bash
# wake1603.sh: task 1603's wait probe (read-only, model-free). Exit 0 once both after-chain jobs have ended, whatever
# their outcome: after1603 (the four shapes' rows, look files and means; started in run 6055) and after1603p (the
# Update's 10 s pair; run 6096). Exit 1 with one fixed line while either still runs.
T=/home/smarton/fasth3/tt-metal/tt-project/state/runs
if [ -e $T/6055/after1603.rc ] && [ -e $T/6096/after1603p.rc ]; then
  echo "t1603: after1603 rc $(cat $T/6055/after1603.rc), after1603p rc $(cat $T/6096/after1603p.rc): the wait is over"; exit 0
fi
echo "t1603: waits for the after-chain jobs (after1603, after1603p)"; exit 1
