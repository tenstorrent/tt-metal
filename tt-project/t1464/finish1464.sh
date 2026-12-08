#!/bin/bash
# finish1464.sh: the on_pass_cmd of task 1464's wait (model-free, safe to run twice).
# It writes the table, and when all 8 S and O rows are in and S is not worse than dense by the rule of
# rows1464.py it posts the note `ROWS flash vbench port` once and writes the done hand-off to $TTP_RESULT.
# Anything else: exit 1 with the reason on the last lines, and the task wakes for a model to judge.
cd /home/smarton/fasth3/tt-metal || exit 1
f=/home/smarton/fasth3/tt-metal/tt-project/state/runs/5393/score1464c
echo "$f.rc: $(cat "$f.rc" 2>/dev/null || echo none); log: $(tail -c 300 "$f.log" 2>/dev/null | tail -n 2 | tr '\n' ' ')"
python3 /home/smarton/fasth3/tt-metal/tt-project/t1464/rows1464.py --finish
rc=$?
[ $rc -eq 0 ] && tt-project/harness/bin/ttp obligation progress o569 "task 1464: VBench rows of the Flash port's arms S and O posted as the note ROWS flash vbench port; table /home/smarton/fasth3/data/t1445/post/vb/ROWS-flash-vbench-port.txt" >/dev/null 2>&1
exit $rc
