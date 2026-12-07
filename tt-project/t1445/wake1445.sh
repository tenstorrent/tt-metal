#!/bin/bash
# Task #1445: read-only wake probe (run from the project root by the daemon). Exit 0 = there is something to read
# and judge; 1 = not yet (one fixed line).
D=/home/smarton/fasth3/tt-metal/tt-project/t1445; R=/home/smarton/fasth3/data/t1445
RUN=/home/smarton/fasth3/tt-metal/tt-project/state/runs/5265
ok() { echo "task 1445: $1"; exit 0; }
ls $D/*.safety_stop > /dev/null 2>&1 && ok "a chain stopped for safety"
if ls $R/post/clips/flashA-*-raw.mp4 > /dev/null 2>&1 && [ -s $R/post/ROWS.txt ] && { [ -s $D/seq-post-a1.rc ] || [ -s $D/seq-post-a1b.rc ]; }; then
  ok "the first Flash clips have their rows"
fi
[ -e $RUN/seq1445.rc ] && [ -e $RUN/seq1445b.rc ] && ok "both sequencers ended"
[ "$(date +%s)" -ge 1796684400 ] && ok "time bound 15:00 PST"
echo "task 1445 waits on blx04 chains flashA1 / flashA1b and the post step of their clips"
exit 1
