#!/bin/bash
# t1385 wake probe (read-only): exit 0 once chain k2b has ended and task 1380 has posted a note that starts
# with "ROWS motion", or once the 90 minutes of the 20:02 PST update are over; exit 1 while not.
RUNS=/home/smarton/fasth3/tt-metal/tt-project/state/runs
if [ "$(date +%s)" -ge 1796535771 ]; then echo "t1385: the 90 minutes are over"; exit 0; fi
if [ -e $RUNS/4977/chain1385c.rc ]; then
  for d in $(ls $RUNS | grep -E '^[0-9]+$' | awk '$1 >= 4981'); do
    grep -q '"TTP_TASK_ID": "1380"' $RUNS/$d/run.json 2>/dev/null || continue
    if grep -qE '^[0-9:]{8} PST (t1380[ :]*)?ROWS motion' $RUNS/$d/progress.md 2>/dev/null; then
      echo "t1385: task 1380's ROWS motion note is in"; exit 0
    fi
  done
fi
echo "t1385: waits on task 1380's ROWS motion note"; exit 1
