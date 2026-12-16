#!/bin/bash
# Task 1949: bash rowsnote1949.sh <rc file of the detached timing step> [<name>]
# Waits for the step's end, writes the timing table of the chain's newest job folder (time1949.py) and posts the ROWS
# note the minute the rows exist. A model-free step: the read of the rows follows in the task's next run.
RC=${1:?rc file}; NAME=${2:-tm1}; Q=/home/smarton/fasth3/data/t1949; K=$Q/job
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
STEPS=$Q/chain-steps.log
ended() { [ -e "$RC" ] || grep -qE " $1 try [0-9]+: job [^ ]+ exit (0|6)\$|^$1 ended with" $STEPS 2>/dev/null; }
table() {  # <label> <out name>: the table of the label's newest job folder, its note posted
  local J O=$Q/rows-$2; J=$(ls -dt $Q/out/$1-j* 2>/dev/null | head -n 1)
  if [ -n "$J" ] && nice -n 19 $PY $K/time1949.py "$J" $O > $O.log 2>&1; then $TTP note "$(cat $O/note.txt)"; return 0; fi
  $TTP note "t1949 timing: job $1 on blx04 gave no table (job folder: ${J:-none}, log $O.log, chain steps $STEPS); the read follows"
  return 1
}
until ended time1; do sleep 20; done
bad=0; table time1 time1 || bad=1
while [ ! -e "$RC" ]; do sleep 20; done
if grep -q " short1 try " $STEPS 2>/dev/null; then table short1 short1 || bad=1; fi
exit $bad
