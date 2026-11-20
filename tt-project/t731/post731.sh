#!/bin/bash
# t731: CPU-only post-processing on blx06, where the raw frames are. No device is opened.
# 1. #702's compare on the ref2v arms (cmp731.py): PSNR/PCC against hifi2, stills, mp4s -> data/t731/cmp/
# 2. #707's audio check on them (audio731.py) -> data/t731/cmp/audio.txt, audio.json
P=/home/smarton/fasth3/tt-metal; W=$P/tt-project/worktrees/t702; D=$P/tt-project/t731; R=/home/smarton/fasth3/data/t731
source $P/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp T702_ROOT=$R
export NUMBA_CACHE_DIR=$R/tmp/numba
mkdir -p $R/tmp $R/cmp; cd $R
ionice -c3 nice -n 15 python -u $D/cmp731.py; rc1=$?
ionice -c3 nice -n 15 python -u $D/audio731.py; rc2=$?
echo "[post731] cmp rc=$rc1 audio rc=$rc2"
[ $rc1 = 0 ] && [ $rc2 = 0 ]
