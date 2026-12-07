#!/bin/bash
# probec1442.sh: read-only wake probe of task #1442 for the chains of seqc1442.sh. Exit 0 once rows wait to be
# judged (arm L3 after chain cC3; the one-switch arms and arm H after the sequencer), 1 while they do not.
D=/home/smarton/fasth3/tt-metal/tt-project/t1442; R=/home/smarton/fasth3/private/eros-adapters
RUN=/home/smarton/fasth3/tt-metal/tt-project/state/runs/5332
[ -e "$R/log/post-cC3.done" ] && [ ! -e "$R/log/judged-cC3" ] && { echo "t1442: rows of arm L3 (chain cC3) are ready to judge"; exit 0; }
[ -e "$R/log/l3rule.done" ] && [ ! -e "$R/log/judged-l3rule" ] && { echo "t1442: the rule rows of arm L3 (ROWS-L3-rule.txt) are ready to judge"; exit 0; }
[ -e "$R/log/post-c.done" ] && [ ! -e "$R/log/judged-c" ] && { echo "t1442: rows of the one-switch arms and arm H are ready to judge"; exit 0; }
[ -e "$RUN/seqc1442.rc" ] && [ -e "$RUN/watchc1442.rc" ] && [ ! -e "$R/log/judged-c" ] && { echo "t1442: sequencer and watcher ended"; exit 0; }
echo "t1442: waiting on the blx04 broker jobs of arm L3, the one-switch arms and arm H (chains cC3, cC1, cC2, cH2)"; exit 1
