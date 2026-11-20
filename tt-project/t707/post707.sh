#!/bin/bash
# t707: CPU-only post-processing on blx06, where the raw frames are. No device is opened.
# 1. #702's compare (cmp702.py) on the new seeds: PSNR/PCC against hifi2, stills, mp4s -> data/t707/cmp/
# 2. audio metrics of seeds 0-4 of both arms (audio707.py) -> data/t707/cmp/audio.txt, audio.json
P=/home/smarton/fasth3/tt-metal; W=$P/tt-project/worktrees/t702; D=$P/tt-project/t707; R=/home/smarton/fasth3/data/t707
source $P/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp T702_ROOT=$R
export NUMBA_CACHE_DIR=$R/tmp/numba
mkdir -p $R/tmp $R/cmp; cd $R
ionice -c3 nice -n 15 python -u $P/tt-project/t702/cmp702.py; rc1=$?
ionice -c3 nice -n 15 python -u $D/audio707.py; rc2=$?
echo "[post707] cmp rc=$rc1 audio rc=$rc2"
[ $rc1 = 0 ] && [ $rc2 = 0 ]
