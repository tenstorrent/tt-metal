#!/bin/bash
# probeb1442.sh: wake probe of task 1442 for the one-switch arms (chains cB1, cB2 through seqb1442). Read-only.
# Exit 0 when a post step has ended whose rows are not yet judged (post-cB1.done without judged-cB1, post-b.done
# without judged-b), or when the sequencer and the watcher have both ended without post-b.done; else one constant
# line and exit 1.
D=/home/smarton/fasth3/tt-metal/tt-project/t1442; R=/home/smarton/fasth3/private/eros-adapters
RUN=/home/smarton/fasth3/tt-metal/tt-project/state/runs/5296
[ -e "$R/log/post-cB1.done" ] && [ ! -e "$R/log/judged-cB1" ] && { echo "t1442: rows of chain cB1 (Ls, Lf) are ready to judge"; exit 0; }
[ -e "$R/log/post-b.done" ] && [ ! -e "$R/log/judged-b" ] && { echo "t1442: rows of the one-switch arms are ready to judge"; exit 0; }
[ -e "$RUN/seqb1442.rc" ] && [ -e "$RUN/watchb1442b.rc" ] && [ ! -e "$R/log/judged-b" ] && { echo "t1442: sequencer and watcher ended"; exit 0; }
echo "t1442: waiting on the blx04 broker jobs of the one-switch arms (chains cB1, cB2)"; exit 1
