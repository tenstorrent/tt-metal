#!/bin/bash
# t1007 wake probe from run 3701 (read-only): exit 0 when a model run has work, 1 while it has none.
#   wake1007e.sh <run dir of land1007e> <end epoch> "<labels whose scoring wakes>"
# 0: land1007e ended non-zero (repair by its exit code, t1007/NOTES.md); or the labels of the third argument all have
# their verdict steps ended (post/<label>.fast.done; 8 or 9 there: no clips, say so); or chain q ended and what it
# rendered of them is scored; or the time bound passed (what is not scored by then cannot land by 20:08 PST 11-29:
# stop it and say so). A landing that ended 0 wakes nothing: land1007e.sh posts its own notes and records.
D=/home/smarton/fasth3/tt-metal/tt-project/t1007; R=/home/smarton/fasth3/data/t1007; RUN=${1:?run dir}; END=${2:?end epoch}
E=${3:?labels}
land=running; [ ! -s $RUN/land1007e.rc ] || land=$(cat $RUN/land1007e.rc)
n=0; r=0; t=0; for l in $E; do t=$((t + 1)); [ ! -e $R/post/$l.fast.done ] || n=$((n + 1)); [ ! -s $D/chain1007q.$l.end ] || r=$((r + 1)); done
msg="t1007: land1007e $land, $r of $t open labels ($E) rendered, $n scored"
if [ "$land" != running ] && [ "$land" != 0 ]; then echo "$msg: the landing failed, repair"; exit 0; fi
[ $n -lt $t ] || { echo "$msg: judge them"; exit 0; }
if [ -e $D/chain1007q.done ] && [ $n -ge $r ]; then echo "$msg: the chain ended, judge what is there"; exit 0; fi
if [ "$(date +%s)" -ge "$END" ]; then echo "$msg: the time bound passed, stop what is not scored"; exit 0; fi
echo "$msg: waiting"; exit 1
