#!/bin/bash
# t731e: CPU-only compare on blx06, where the raw frames are (cmp731e.py). No device is opened.
P=/home/smarton/fasth3/tt-metal; W=$P/tt-project/worktrees/t702; D=$P/tt-project/t731e; R=/home/smarton/fasth3/data/t731e
source $P/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp T702_ROOT=$R
mkdir -p $R/tmp $R/cmp; cd $R
ionice -c3 nice -n 15 python -u $D/cmp731e.py; rc=$?
echo "[post731e] cmp rc=$rc"
exit $rc
