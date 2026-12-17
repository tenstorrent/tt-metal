#!/bin/bash
# Task 1971, run 8173: the wake probe for the lane chains on yyz2-c21u08 (t1971-c21 of run 8152: j17 and j19, the
# sound cells; t1971-c21x of run 8173: what is left of them, then j20, seeds 45-50 of fl10p4 and st6). Read only.
# Exit 0 once the second chain has ended (whatever its code), or once a job's rows are written and not yet read by a
# model run (the run that posts them touches c21-<job>.read); 1 while neither (the same line each time).
RC=/home/smarton/fasth3/tt-metal/tt-project/state/runs/8173/t1971-c21x.rc
D=/home/smarton/fasth3/data/t1971
if [ -e $RC ]; then echo "t1971-c21x ended, rc $(head -c 8 $RC | tr -d '\n')"; exit 0; fi
for j in j17 j19 j20; do
  if grep -q "^[0-9:]* PST $j: all cells done" $D/c21.state 2> /dev/null && [ ! -e $D/c21-$j.read ]; then
    echo "t1971: the rows of lane job $j are there"; exit 0
  fi
done
echo "t1971: the lane chains t1971-c21 and t1971-c21x are still running (they wait on the yyz2-c21u08 broker)"
exit 1
