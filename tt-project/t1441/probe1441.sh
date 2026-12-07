#!/bin/bash
# probe1441.sh: read-only wait probe of task 1441 (run from the project root). Exit 0 once both pairs of the control2
# table (chain c2: res_multistep, chain c3: Euler) are measured or their chains ended; 1 while one has not.
cd /home/smarton/fasth3/tt-metal || exit 2
T=tt-project/t1441
RUN=tt-project/state/runs/5220
j2=$(awk '$2=="job"{id=$3} END{print id}' "$T/c2.state" 2>/dev/null)
j3=$(awk '$2=="job"{id=$3} END{print id}' "$T/c3.state" 2>/dev/null)
d2=0; d3=0
if test -e $T/post.c2.done || test -e $RUN/go1441.rc; then d2=1; fi
if test -e $T/post.c3.done || test -e $RUN/go1441e.rc; then d3=1; fi
if test $d2 = 1 && test $d3 = 1; then
  echo "t1441 control2: both chains ended (c2 job ${j2:-none}: $(cat $T/post.c2.done 2>/dev/null || echo no rows); c3 job ${j3:-none}: $(cat $T/post.c3.done 2>/dev/null || echo no rows))"
  exit 0
fi
echo "t1441 waiting on the blx04 broker: the control2 jobs of chains c2 and c3 (owl scene, text matched and as written, both steps) have not both ended"
exit 1
