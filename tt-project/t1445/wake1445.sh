#!/bin/bash
# Task #1445 wake probe (read-only, run from the project root): exit 0 when a stage of the port arms ended that no run has
# read yet, 1 while not. A run that read a stage touches /home/smarton/fasth3/data/t1445/wake/seen-<stage>.
# Stages (seq1445e.sh, run 5329): task 1456's port clips copied and measured (post-s56.rc), the post step of chain
# flashS3 (post-s3.rc), the sequencer's end (chain flashO3 and its post step). Arm A's stages are all read.
D=/home/smarton/fasth3/tt-metal/tt-project/t1445; R=/home/smarton/fasth3/data/t1445
RUNE=/home/smarton/fasth3/tt-metal/tt-project/state/runs/5329
ok() { echo "task 1445: $1"; exit 0; }
ls $D/*.safety_stop > /dev/null 2>&1 && ok "a chain stopped for safety"
[ -e $R/post-s56.rc ] && [ ! -e $R/wake/seen-posts56 ] && ok "task 1456's port clips are copied and measured"
[ -e $R/hitch-s56.rc ] && [ ! -e $R/wake/seen-hitch56 ] && ok "arm S tracking shots are read (hitch rows)"
[ -e $R/post-s3.rc ] && [ ! -e $R/wake/seen-posts3 ] && ok "the post step of arm S (chain flashS3) ended"
[ -e $RUNE/seq1445e.rc ] && [ ! -e $R/wake/seen-seqe ] && ok "the port sequencer ended"
[ "$(date +%s)" -ge "$(cat $R/wake/bound 2>/dev/null || echo 1796690700)" ] && ok "time bound"
echo "task 1445 waits on blx04 chains flashS3 / flashO3 (port arms on the land head), task 1456's tracking shots and their post steps"
exit 1
