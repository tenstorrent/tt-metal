#!/bin/bash
# Task 1949's wait probe (read only): exit 0 once job time1 ended, the chain ended, or the yyz2-c21u08 staging of
# task 1946 is up while job time1 has not started on blx04 (order 6511: send to the box that starts it sooner).
Q=/home/smarton/fasth3/data/t1949
RC=/home/smarton/fasth3/tt-metal/tt-project/state/runs/7808/t1949-chain2.rc
if [ -e "$RC" ]; then echo "t1949: chain ended"; exit 0; fi
if grep -qE " time1 try [0-9]+: job [^ ]+ exit (0|6)\$|^time1 ended with" $Q/chain-steps.log 2>/dev/null; then
  echo "t1949: job time1 ended, rows to read"; exit 0
fi
if [ -e /home/smarton/fasth3/data/t1946/job/c21u08-staging.txt ] && ! ls -d $Q/out/time1-j* > /dev/null 2>&1; then
  echo "t1949: yyz2-c21u08 staging is up and job time1 has not started on blx04"; exit 0
fi
echo "t1949: waits on the blx04 broker (chain t1949-chain2) or the yyz2-c21u08 staging"
exit 1
