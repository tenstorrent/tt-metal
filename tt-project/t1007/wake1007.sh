#!/bin/bash
# wake1007.sh: the task's wait. Exit 0 once the first cell's CPU steps are done (post/p4.done) or one of the detached
# jobs of run 3585 ended; 1 while they run. Read-only.
G=/home/smarton/fasth3/tt-metal; P=/home/smarton/fasth3/data/t1007/post; RD=$G/tt-project/state/runs/3585
[ ! -e $P/p4.done ] || { echo "t1007: p4 post steps done ($(cat $P/p4.done) failed)"; exit 0; }
for n in chain1007b xchain1007b post1007; do
  if [ -e $RD/$n.rc ] || $G/tt-project/harness/bin/ttp detach --check $RD/$n.rc > /dev/null 2>&1; then echo "t1007: $n ended"; exit 0; fi
done
echo "t1007: waiting on the p4 cell (blx04 behind sulphur's hold; exabox copy $(tail -1 $G/tt-project/t1007/xcopy.have 2> /dev/null | cut -c1-20))"; exit 1
