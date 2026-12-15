#!/bin/bash
# beat1917f.sh (run 7674): one timed progress record on obligation o942 at 12:50 PST 12-15, so the 2 h rule holds while
# task 1917 sleeps on Quad's free note for yyz2-c31u02. It connects to no box and starts no job: it reads local files only.
cd /home/smarton/fasth3/tt-metal/tt-project || exit 2
P=/home/smarton/fasth3/private/t1917
while [ "$(date +%s)" -lt 1797367800 ]; do sleep 60; done
if [ -s $P/note-fw-twin-forward4-local.txt ]; then S="the forward-4 bar is posted ($P/note-fw-twin-forward4-local.txt)"
elif ls state/runs/*/t1917-watchc31.started > /dev/null 2>&1; then S="the run on yyz2-c31u02 was restarted from block 40 of forward 4 and its watcher is running; the bar follows about 70 min after the start"
else S="still waiting for Quad's free note for yyz2-c31u02 (nothing of ours runs there); the bar follows about 70 min after the restart"; fi
ttp obligation --task 1917 progress o942 "12:50 PST timed record, no model run: the correctness item went to ltx-rt-mac 10:54 PST with every row in hand (rows table $P/ROWS.md); fl107 half-precision bar at forward 4 and the final latent: $S"
