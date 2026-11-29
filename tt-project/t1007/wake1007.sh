#!/bin/bash
# t1007 wake probe (read-only): exit 0 when a model run has work, 1 while it has none.
#   wake1007.sh <run dir of land1007b and watch1007> <end epoch> ["<labels whose scoring alone wakes>"]
# 0: land1007b ended non-zero (repair by its exit code, t1007/NOTES.md); or the text and start-frame labels are all
# scored (judge them); or the labels of the third argument are; or the chain ended and what it rendered is scored; or
# the time bound passed.
D=/home/smarton/fasth3/tt-metal/tt-project/t1007; R=/home/smarton/fasth3/data/t1007; RUN=${1:?run dir}; END=${2:?end epoch}
E=${3:-}
L="qt4p qt4l qi4p qi4l qt8p qt8l qi8p qi8l"
land=running; [ ! -s $RUN/land1007b.rc ] || land=$(cat $RUN/land1007b.rc)
n=0; r=0; for l in $L; do [ ! -e $R/post/$l.fast.done ] || n=$((n + 1)); [ ! -s $D/chain1007q.$l.end ] || r=$((r + 1)); done
msg="t1007: land1007b $land, $r of 8 text and start-frame labels rendered, $n scored"
if [ "$land" != running ] && [ "$land" != 0 ]; then echo "$msg: the landing failed, repair"; exit 0; fi
if [ -n "$E" ]; then e=1; for l in $E; do [ -e $R/post/$l.fast.done ] || e=0; done
  [ $e = 0 ] || { echo "$msg: $E scored, judge them"; exit 0; }; fi
if [ $n = 8 ]; then echo "$msg: judge them"; exit 0; fi
if [ -e $D/chain1007q.done ] && [ $n -ge $r ]; then echo "$msg: the chain ended, judge what is there"; exit 0; fi
if [ "$(date +%s)" -ge "$END" ]; then echo "$msg: the time bound passed, judge what is there"; exit 0; fi
echo "$msg: waiting"; exit 1
