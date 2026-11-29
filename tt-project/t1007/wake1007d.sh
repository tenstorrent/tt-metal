#!/bin/bash
# t1007 wake probe from run 3693 (read-only): exit 0 when a model run has work, 1 while it has none.
#   wake1007c.sh <run dir of land1007d> <end epoch> "<labels whose scoring wakes>"
# 0: land1007d ended non-zero (repair by its exit code, t1007/NOTES.md); or the labels of the third argument are all
# scored (judge them); or chain q ended and what it rendered is scored; or the time bound passed (stop what is not
# scored and say so). A landing that ended 0 wakes nothing: land1007d.sh posts its own notes and records.
D=/home/smarton/fasth3/tt-metal/tt-project/t1007; R=/home/smarton/fasth3/data/t1007; RUN=${1:?run dir}; END=${2:?end epoch}
E=${3:?labels}
L="qi4p qi4l qt8p qt8l qi8p qi8l"
land=running; [ ! -s $RUN/land1007d.rc ] || land=$(cat $RUN/land1007d.rc)
n=0; r=0; for l in $L; do [ ! -e $R/post/$l.fast.done ] || n=$((n + 1)); [ ! -s $D/chain1007q.$l.end ] || r=$((r + 1)); done
msg="t1007: land1007d $land, $r of 6 open labels rendered, $n scored"
if [ "$land" != running ] && [ "$land" != 0 ]; then echo "$msg: the landing failed, repair"; exit 0; fi
e=1; for l in $E; do [ -e $R/post/$l.fast.done ] || e=0; done
[ $e = 0 ] || { echo "$msg: $E scored, judge them"; exit 0; }
if [ -e $D/chain1007q.done ] && [ $n -ge $r ]; then echo "$msg: the chain ended, judge what is there"; exit 0; fi
if [ "$(date +%s)" -ge "$END" ]; then echo "$msg: the time bound passed, judge what is there"; exit 0; fi
echo "$msg: waiting"; exit 1
