#!/bin/bash
# Task 1971, wake probe of run 8065's hand-off (read-only). Exit 0 once a model run has something to judge:
# fl6's nine-seed sound cell of job j17 is done (the 'VERDICT fl6' line), or chain t1971-c9 has ended (its .rc),
# or the poster has ended (its .rc: all rows posted, or both jobs ended). Else one fixed line and exit 1.
D=/home/smarton/fasth3/data/t1971
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/8065
if [ -e $D/out/j17/done-fl6s ] || [ -s $R/t1971-c9.rc ] || [ -s $R/t1971-post.rc ]; then
  echo "t1971: fl6's sound cell is done, or chain c9 or the poster has ended"
  exit 0
fi
echo "t1971: waiting on chain c9 at the blx04 broker (j18, then j17 with fl6's nine-seed sound cell) and on the CPU motion lines"
exit 1
