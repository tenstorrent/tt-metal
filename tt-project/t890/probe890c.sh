#!/bin/bash
# t890 wait probe, round c (retry_when; read-only): exit 0 once the wake has something to judge, 1 while it has not.
# Over when both detached jobs of run 3331 have ended, whatever their outcome: post890c (the fast score lines on
# blx04's places, the CPU steps, the tables and the sheet) and score890x (the other score lines on exabox CPUs);
# or at 23:30 PST 11-27, to judge what is in by then.
B=/home/smarton/fasth3/tt-metal/tt-project; T=$B/harness/bin/ttp; S=$B/state/runs/3331
$T detach --check $S/post890c.rc > /dev/null 2>&1; p=$?
$T detach --check $S/score890x.rc > /dev/null 2>&1; x=$?
over() { [ "$1" = 0 ] || [ "$1" = 4 ]; }
if over $p && over $x; then echo "t890: post-processing and exabox scoring ended (check rc $p, $x)"; exit 0; fi
[ "$(date +%s)" -ge 1795851000 ] && { echo "t890: 23:30 PST reached, scoring still runs (check rc $p, $x)"; exit 0; }
echo "t890: waits on scoring (post890c check rc $p, score890x check rc $x) or 23:30 PST"; exit 1
