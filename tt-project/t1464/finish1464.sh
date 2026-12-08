#!/bin/bash
# finish1464.sh: the on_pass_cmd of task 1464's second wait (model-free, safe to run twice).
# It writes the table, and when all 8 S and O rows are in and S is not worse than dense by the rule of
# rows1464.py it posts the note `ROWS flash vbench port` once and writes the done hand-off to $TTP_RESULT.
# Anything else: exit 1 with the reason on the last lines, and the task wakes for a model to judge
# (score1445c gone without rows: start list-port.txt again, spec step 3).
cd /home/smarton/fasth3/tt-metal || exit 1
for f in /home/smarton/fasth3/tt-metal/tt-project/state/runs/5345/score1445c /home/smarton/fasth3/tt-metal/tt-project/state/runs/5370/score1464b; do
    echo "$f.rc: $(cat "$f.rc" 2>/dev/null || echo none); log: $(tail -c 300 "$f.log" 2>/dev/null | tail -n 2 | tr '\n' ' ')"
done
exec python3 /home/smarton/fasth3/tt-metal/tt-project/t1464/rows1464.py --finish
