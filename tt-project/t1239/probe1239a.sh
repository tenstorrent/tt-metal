#!/bin/bash
# probe1239a.sh: retry_when of task #1239 from run 4551 on. Read-only.
# Exit 0 once arm A's chain ended (c1239a.done: its jobs ran and its clip is exported, or it gave up), or once the
# step go1239 itself ended; 1 while arm A still waits for room or runs. Arm M may still run at that wake.
T=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
R=${T1239_RUNDIR:-/home/smarton/fasth3/tt-metal/tt-project/state/runs/4522}; D=/home/smarton/fasth3/tt-metal/tt-project/t1239
if [ -s $D/c1239a.done ]; then
  echo "t1239: arm A's chain ended (rc $(cat $D/c1239a.done)), jobs so far $(cat $D/*.ran 2>/dev/null | sort -u | grep -c .)"; exit 0; fi
$T detach --check $R/go1239.rc > /dev/null 2>&1; m=$?
if [ $m != 1 ]; then echo "t1239: the step go1239 ended (check rc $m): $(cat $D/go1239.done 2>/dev/null)"; exit 0; fi
echo "t1239: waiting on arm A (step go1239): $(tail -1 $D/c1239a.log 2>/dev/null | cut -c1-170)"; exit 1
