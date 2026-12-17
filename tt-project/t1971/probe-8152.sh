#!/bin/bash
# Task 1971, run 8152: the wake probe for the lane chain t1971-c21 (yyz2-c21u08). Read only.
# Exit 0 once the chain has ended (whatever its code), 1 while it runs (the same line each time).
RC=/home/smarton/fasth3/tt-metal/tt-project/state/runs/8152/t1971-c21.rc
if [ -e $RC ]; then echo "t1971-c21 ended, rc $(head -c 8 $RC | tr -d '\n')"; exit 0; fi
echo "t1971: the lane chain t1971-c21 is still running (waits on the yyz2-c21u08 broker)"
exit 1
