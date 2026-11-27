#!/bin/bash
# t790 wake probe (read-only, model-free; run from anywhere). Exit 0 when there is something to read and judge:
# the blx04 chain of batch.plan ended, or the exabox 10Eros-Max run ended and is not fetched yet, or its submit
# ended without a run. Exit 1 while both still wait or run; 255 when the exabox alias is down.
SUB=x790sub2; P=/home/smarton/fasth3/tt-metal/tt-project; RUN=$P/state/runs/3028; C=/home/smarton/fasth3/data/t790/chain
if [ -e $C/batch.done ]; then echo "t790: blx04 chain ended (rc $(cat $C/batch.done))"; exit 0; fi
if [ -e $RUN/$SUB.rc ]; then
  x=$(sed -n 's/^run=//p' $RUN/$SUB.log | tail -1)
  [ -n "$x" ] || { echo "t790: exabox submit ended without a run (rc $(cat $RUN/$SUB.rc))"; exit 0; }
  if [ ! -d /home/smarton/fasth3/data/exabox/$x ]; then
    $P/exabox/submit.sh status $x > /dev/null 2>&1; rc=$?
    [ $rc != 0 ] || { echo "t790: exabox run $x ended, not fetched yet"; exit 0; }
    [ $rc != 255 ] || { echo "t790: exabox alias down, run $x unknown"; exit 255; }
  fi
fi
echo "t790: waiting on the blx04 chain ($(tail -1 $C/batch.results 2>/dev/null | cut -c1-80)) and the exabox run"; exit 1
