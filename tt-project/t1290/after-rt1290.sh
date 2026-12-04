#!/bin/bash
# Task #1290: the s4b job (the switch run starting from Mystic) is submitted once the tree's own switch test (chain
# chain1290-rt, label rt) has passed on blx04; when it did not pass, nothing is submitted and this exits 3: the test
# is fixed first, and the last job of the task's 4 goes to the new head.
D=/home/smarton/fasth3/tt-metal/tt-project/t1290; R=/home/smarton/fasth3/data/t1290; TREE=$1
while [ ! -e $D/chain1290-rt.done ]; do sleep 20; done
if [ ! -e $R/out/rt/done ]; then
  echo "the tree's switch test did not pass (chain1290-rt ended $(cat $D/chain1290-rt.done)): s4b not submitted"
  exit 3
fi
exec bash $D/chain1290.sh chain1290-s4b s4b v1tm025 "$TREE" 1
