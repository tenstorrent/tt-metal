#!/bin/bash
# wake1487.sh: retry_when of task 1487's wait after run 5558. Reads only. Exit 0 when the read of the second commit's
# device job (blx04 job 055, detached as readp1487 in run 5558) ended, whatever its exit, or when GitHub answers from
# blx04 while the first commit is not pushed; else 1 with one fixed line.
D=$(cd "$(dirname "$0")" && pwd)
/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/5558/readp1487.rc >/dev/null 2>&1; c=$?
if [ $c = 0 ] || [ $c = 4 ]; then
  echo "task 1487: the read of the second commit's device job ended (rc $(cat /home/smarton/fasth3/tt-metal/tt-project/state/runs/5558/readp1487.rc 2>/dev/null || echo none))"; exit 0
fi
if [ ! -s $D/push1.marker ] && bash $D/gh1487.sh >/dev/null; then
  echo "task 1487: GitHub answers from blx04 and the first commit is not pushed"; exit 0
fi
echo "task 1487: waiting on blx04 job 055 with its read, and on GitHub from blx04"; exit 1
