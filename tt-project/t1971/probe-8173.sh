#!/bin/bash
# Task 1971, run 8173: the wake probe for the lane chains on yyz2-c21u08 (t1971-c21 of run 8152: j17 and j19, the
# sound cells; t1971-c21x of run 8173: what is left of them, then j20, seeds 45-50 of fl10p4 and st6; t1971-c21y of
# run 8173: after it j21, tx10's sound on seeds 45-50) and for the CPU rescore t1971-cpud. Read only.
# Exit 0 once the last chain has ended (whatever its code), or once a job's rows are written and not yet read by a
# model run (the run that posts them touches c21-<job>.read; for the rescore cpud.read); 1 while neither (the same
# line each time).
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/8173
D=/home/smarton/fasth3/data/t1971
if [ -e $R/t1971-c21y.rc ]; then echo "t1971-c21y ended, rc $(head -c 8 $R/t1971-c21y.rc | tr -d '\n')"; exit 0; fi
for j in j17 j19 j20 j21; do
  if grep -q "^[0-9:]* PST $j: all cells done" $D/c21.state 2> /dev/null && [ ! -e $D/c21-$j.read ]; then
    echo "t1971: the rows of lane job $j are there"; exit 0
  fi
done
if [ -e $R/t1971-cpud.rc ] && [ ! -e $D/cpud.read ]; then echo "t1971: the CPU rescore has ended"; exit 0; fi
echo "t1971: the lane chains t1971-c21, t1971-c21x and t1971-c21y are still running (they wait on the yyz2-c21u08 broker)"
exit 1
