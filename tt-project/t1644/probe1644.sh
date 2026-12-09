#!/bin/bash
# Task #1644, run 6286: the wait check of the nine-seed look (read-only, seconds).
# exit 0: the quick-read step wide1644q is over (any outcome), or 10:20 EST 12-09 has passed with no lane hold of
# ours started on yyz2-d30u08 (the coordinator's 30-minute line: the look then moves to blx04's broker). 1: not yet.
P=/home/smarton/fasth3/tt-metal/tt-project; RUN=$P/state/runs/6286
if $P/harness/bin/ttp detach --check $RUN/wide1644q.rc > /dev/null 2>&1; then
  echo "task #1644: the nine-seed look's chain is over"; exit 0
fi
if [ "$(date +%s)" -ge 1796829600 ] && ! grep -q 'hold try' $RUN/wide1644e.log 2> /dev/null \
   && ! $P/harness/bin/ttp lock --probe yyz2-d30u08 2>&1 | grep -q 'task #1644 '; then
  echo "task #1644: over 30 minutes on yyz2-d30u08's queue with no hold started"; exit 0
fi
echo "task #1644: waits on the nine-seed look (chain wide1644e on yyz2-d30u08, then the quick read wide1644q)"; exit 1
