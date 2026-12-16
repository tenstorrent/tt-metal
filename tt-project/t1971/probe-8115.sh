#!/bin/bash
# Task 1971, wake probe of run 8115's hand-off (read-only). Exit 0 once a model run has something to judge:
#   - fl6's nine-seed sound cell of job j17 is done and no 'VERDICT fl6' line of the re-read is on record
#     ($D/verdict-fl6-reread.txt, written by the run that posts it);
#   - chain t1971-c9 has ended (its .rc: j19's picker cells, the tx10p4 line, the table);
#   - the follow-on poster has ended (its .rc);
#   - from 17:15 PST 12-16 on, while the CPU motion line of st6 or fl15 is not in the posted record (order o1077 is due
#     17:55 PST; the first poster stops at 17:25 PST).
# Else one fixed line and exit 1.
D=/home/smarton/fasth3/data/t1971
R0=/home/smarton/fasth3/tt-metal/tt-project/state/runs/8065
R1=/home/smarton/fasth3/tt-metal/tt-project/state/runs/8115
P=$D/posted-8065.txt
if [ -e $D/out/j17/done-fl6s ] && [ ! -s $D/verdict-fl6-reread.txt ]; then echo "t1971: fl6's sound cell is done: VERDICT fl6 is due"; exit 0; fi
if [ -s $R0/t1971-c9.rc ]; then echo "t1971: chain c9 has ended"; exit 0; fi
if [ -s $R1/t1971-post2.rc ]; then echo "t1971: the follow-on poster has ended"; exit 0; fi
if [ "$(date +%s)" -ge 1797470100 ] && ! { grep -q "^cpu-st6	" $P && grep -q "^cpu-fl15	" $P; }; then
  echo "t1971: 17:15 PST passed and the CPU motion line of st6 or fl15 is not posted"; exit 0
fi
echo "t1971: waiting on chain c9 at the blx04 broker (j17 with fl6's nine-seed sound cell, then j19) and on the CPU motion lines of st6, fl15, tx5, st5"
exit 1
