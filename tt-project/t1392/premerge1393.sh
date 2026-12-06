#!/bin/bash
# Task #1393: runs premerge1392.py on CPU (through fasth3-cpu) with the tree copy and build of run1392.sh's label au.
# usage: premerge1393.sh [<out folder>]     exit 0: the folder holds index.json (made now or before).
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; R6=/home/smarton/fasth3/data/t1386; R=/home/smarton/fasth3/data/t1392; D=$P/t1392
SHA=f08d45a1ebf12d3838515acd790ec42a60e6e1cf; B=$P/worktrees/t1140-land; W=$R6/tree-${SHA:0:12}
OUT=${1:-$R/premerged-au}
[ "$(cat $W/COMMIT 2>/dev/null)" = "$SHA" ] || { echo "T1393 premerge: no tree copy of $SHA at $W"; exit 3; }
[ ! -e "$OUT/index.json" ] || { echo "T1393 premerge: $OUT is already made"; exit 0; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 \
  TT_METAL_CACHE=$R6/jit T1392_COMMIT=$SHA
mkdir -p $R/tmp; cd $R/tmp || exit 3
exec $P/harness/bin/fasth3-cpu python -u $D/premerge1392.py "$OUT"
