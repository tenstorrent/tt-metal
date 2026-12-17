#!/bin/bash
# Task 1971, run 8152: the wake probe for the lane chain t1971-c21 (yyz2-c21u08). Read only.
# Exit 0 once the chain has ended (whatever its code) or once a job's sound rows are there and not yet read by a
# model run (the run that posts them touches c21-<job>.read); 1 while neither (the same line each time).
RC=/home/smarton/fasth3/tt-metal/tt-project/state/runs/8152/t1971-c21.rc
D=/home/smarton/fasth3/data/t1971
if [ -e $RC ]; then echo "t1971-c21 ended, rc $(head -c 8 $RC | tr -d '\n')"; exit 0; fi
for j in j17 j19; do
  if [ -s $D/c21-$j.sound.txt ] && [ ! -e $D/c21-$j.read ]; then echo "t1971: the sound rows of lane job $j are there"; exit 0; fi
done
echo "t1971: the lane chain t1971-c21 is still running (waits on the yyz2-c21u08 broker)"
exit 1
