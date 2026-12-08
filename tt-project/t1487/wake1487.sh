#!/bin/bash
# wake1487.sh: retry_when of task 1487's wait after run 5572. Reads only. Exit 0 when the read of the off-arm rerun
# of the second commit (chain p0e1487, the same spec as blx04 job 070, which hung at load; detached as readr1487 in
# run 5572) ended, whatever its exit, or when GitHub answers from blx04 while the first commit is not pushed; else 1
# with one fixed line.
D=$(cd "$(dirname "$0")" && pwd); RC=/home/smarton/fasth3/tt-metal/tt-project/state/runs/5572/readr1487.rc
if [ ! -e $D/readr1487.judged ]; then
  /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check $RC >/dev/null 2>&1; c=$?
  if [ $c = 0 ] || [ $c = 4 ]; then
    echo "task 1487: the read of the second commit's off-arm rerun ended (rc $(cat $RC 2>/dev/null || echo none))"; exit 0
  fi
fi
if [ ! -s $D/push1.marker ] && bash $D/gh1487.sh >/dev/null; then
  echo "task 1487: GitHub answers from blx04 and the first commit is not pushed"; exit 0
fi
echo "task 1487: waiting on GitHub from blx04, and on the off-arm rerun (chain p0e1487) with its read while that is not judged"; exit 1
