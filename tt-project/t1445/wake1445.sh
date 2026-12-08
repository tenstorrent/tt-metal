#!/bin/bash
# Task #1445 wake probe (read-only, run from the project root): exit 0 when a stage of the port arms ended that no run has
# read yet, 1 while not. A run that read a stage touches /home/smarton/fasth3/data/t1445/wake/seen-<stage>.
# Stages (seq1445f.sh, run 5336): arm O's 4 s twins measured (post-o3.rc), arm S at 10 s measured (post-s5.rc), the
# sequencer's end (chain flashO4 and its post step); from run 5329's watchers: task 1456's port clips copied and
# measured (post-s56.rc), the pan-hitch read of arm S's tracking shots (hitch-s56.rc). Arm A's stages are all read.
D=/home/smarton/fasth3/tt-metal/tt-project/t1445; R=/home/smarton/fasth3/data/t1445
RUNS=/home/smarton/fasth3/tt-metal/tt-project/state/runs
ok() { echo "task 1445: $1"; exit 0; }
ls $D/*.safety_stop > /dev/null 2>&1 && ok "a chain stopped for safety"
[ -e $R/post-o3.rc ] && [ ! -e $R/wake/seen-posto3 ] && ok "arm O's 4 s twins are measured (seed-42 split, fourway)"
[ -e $R/hitch-s56.rc ] && [ ! -e $R/wake/seen-hitch56 ] && ok "arm S tracking shots are read (hitch rows)"
[ -e $R/post-s56.rc ] && [ ! -e $R/wake/seen-posts56b ] && ok "task 1456's port clips are copied and measured"
F=/home/smarton/fasth3/data/t1445; Q=/home/smarton/fasth3/tt-metal/tt-project/state/runs/5336/seq1445f.rc
[ -e $F/final.rc ] && [ ! -e $F/wake/seen-final ] && { echo "task 1445: the port's final rows are written (final.rc $(cat $F/final.rc), post/FINAL.txt)"; exit 0; }
[ -e $Q ] && [ ! -e $F/final.rc ] && [ -n "$(find $Q -mmin +60 2>/dev/null)" ] && { echo "task 1445: the port sequencer ended over 60 min ago and final.rc is missing"; exit 0; }
[ "$(date +%s)" -ge "$(cat $R/wake/bound 2>/dev/null || echo 1796690700)" ] && ok "time bound"
echo "task 1445 waits on blx04 chains flashO3 / flashS5 / flashO4 (port arms on the land head), task 1456's tracking shots and their post steps"
exit 1
