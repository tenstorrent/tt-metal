#!/bin/bash
# Task 1942: bash rowsnote1942.sh <rc file of the detached timing chain>
# Waits for the chain's end, writes the timing table of its newest job folder (time1942.py) and posts the ROWS note
# the minute the rows exist. A model-free step: the read of the rows follows in the task's next run.
RC=${1:?rc file}; Q=/home/smarton/fasth3/data/t1942; K=$Q/job
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
while [ ! -e "$RC" ]; do sleep 20; done
J=$(ls -dt $Q/out/time-j* 2>/dev/null | head -n 1)
if [ -n "$J" ] && nice -n 19 $PY $K/time1942.py "$J" $Q/rows-time > $Q/rows-time.log 2>&1; then
  $TTP note "$(cat $Q/rows-time/note.txt)"
else
  $TTP note "t1942 timing: the chain ended with exit $(cat "$RC"), no table yet (job folder ${J:-none}, log $Q/rows-time.log); the read follows"
  exit 1
fi
