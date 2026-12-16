#!/bin/bash
# Task 1949: bash rowsnote1949.sh <rc file of the detached timing step> [<name>]
# Waits for the step's end, writes the timing table of its job folder (time1949.py) and posts the ROWS note the minute
# the rows exist. blx04: the chain's newest job folder; yyz2-c21u08: the folder(s) send1942c.sh named in time3.final
# (two when the arms went as two jobs, each with its own plain twin: one table and one note each).
# A model-free step: the read of the rows follows in the task's next run.
RC=${1:?rc file}; NAME=${2:-tm3}; Q=/home/smarton/fasth3/data/t1949; K=$Q/job
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
while [ ! -e "$RC" ]; do sleep 20; done
BOX=$(cat $Q/$NAME.box 2>/dev/null)
if [ "$BOX" = yyz2-c21u08 ]; then JS=$(cat $Q/time3.final 2>/dev/null); else JS=$(ls -dt $Q/out/time3-j* 2>/dev/null | head -n 1); fi
n=0; bad=0
for J in $JS; do
  n=$((n + 1)); O=$Q/rows-time$n
  if nice -n 19 $PY $K/time1949.py "$J" $O > $O.log 2>&1; then $TTP note "$(cat $O/note.txt)"; else bad=1; fi
done
if [ $n = 0 ] || [ $bad = 1 ]; then
  $TTP note "t1949 timing: the step ended with exit $(cat "$RC") on ${BOX:-no box}, a table is missing (job folders: ${JS:-none}, logs $Q/rows-time*.log); the read follows"
  exit 1
fi
