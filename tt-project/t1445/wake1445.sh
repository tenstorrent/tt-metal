#!/bin/bash
# Task #1445 wake probe (read-only, run from the project root): exit 0 when a stage of arm A ended that no run has
# read yet, 1 while not. A run that read a stage touches /home/smarton/fasth3/data/t1445/wake/seen-<stage>.
D=/home/smarton/fasth3/tt-metal/tt-project/t1445; R=/home/smarton/fasth3/data/t1445
RUN=/home/smarton/fasth3/tt-metal/tt-project/state/runs/5265
RUNC=/home/smarton/fasth3/tt-metal/tt-project/state/runs/5307
ok() { echo "task 1445: $1"; exit 0; }
ls $D/*.safety_stop > /dev/null 2>&1 && ok "a chain stopped for safety"
[ -s $D/flashA2.done ] && [ ! -e $R/wake/seen-a2 ] && ok "chain flashA2 ended"
[ -s $D/flashA3.done ] && [ ! -e $R/wake/seen-a3 ] && ok "chain flashA3 ended"
[ -e $RUN/seq1445.rc ] && [ ! -e $R/wake/seen-seq ] && ok "the sequencer ended"
[ -s $D/flashA4.done ] && [ ! -e $R/wake/seen-a4 ] && ok "chain flashA4 ended"
[ -e $RUNC/seq1445c.rc ] && [ ! -e $R/wake/seen-seqc ] && ok "the follow-on sequencer ended"
[ "$(date +%s)" -ge "$(cat $R/wake/bound 2>/dev/null || echo 1796683200)" ] && ok "time bound"
echo "task 1445 waits on blx04 chains flashA3 / flashA4 and the post step of their clips"
exit 1
