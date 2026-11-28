#!/bin/bash
# wait946.sh: exit 0 once the push of the switch has ended and chain946 has its fast scores (or has ended); 1 while not.
B=/home/smarton/fasth3/tt-metal/tt-project; T=$B/harness/bin/ttp
rc=0; $T push --result $B/state/pushes/t946-20261128-110542-229266.json > /dev/null 2>&1 || rc=$?
[ $rc != 1 ] || { echo "t946 waits on: the push of the H3_SOL_POOLED switch to ltx-rt"; exit 1; }
if [ ! -e /home/smarton/fasth3/data/t946/postfast.done ]; then
  rc=0; $T detach --check $B/state/runs/3413/chain946.rc > /dev/null 2>&1 || rc=$?
  [ $rc != 1 ] || { echo "t946 waits on: blx04 job and the fast scoring of chain946 ($(tail -1 $B/t946/chain946.results 2>/dev/null | cut -c1-80))"; exit 1; }
fi
echo "t946: the push has ended and chain946 has its results"; exit 0
