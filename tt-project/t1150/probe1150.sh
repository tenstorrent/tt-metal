#!/bin/bash
# retry_when of task 1150 (run 4183): exit 0 once the split's first three chains (e0, e1, ox) have
# ended, the page job pgs2 has ended, or one of the detached sequences is lost; 1 while none of these.
D=/home/smarton/fasth3/tt-metal/tt-project/t1150
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/4183
if [ -e "$R/pgs2.rc" ]; then echo "task 1150: the page job pgs2 ended (rc $(cat "$R/pgs2.rc" 2>/dev/null))"; exit 0; fi
for q in q1 q2 q3 pgs2; do
  if [ -e "$R/$q.lost" ]; then echo "task 1150: detached job $q is lost"; exit 0; fi
done
n=0; for c in e0 e1 ox; do [ -e "$D/$c.done" ] && n=$((n + 1)); done
if [ "$n" -eq 3 ]; then echo "task 1150: the split's first three chains (e0, e1, ox) ended"; exit 0; fi
echo "task 1150: waits on blx04's line: $n of the split's first 3 chains ended"
exit 1
