#!/bin/bash
# #1440 noise check, CPU only: noise1440.py once per tree, on task #1140's build's ttnn. No device is opened
# (the daemon's device mask stays as it is).
set -u
P=/home/smarton/fasth3/tt-metal/tt-project
B=$P/worktrees/t1140-land
D=/home/smarton/fasth3/data/t1440
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
mkdir -p $D/noise
for T in /home/smarton/fasth3/data/t1440/tree-349d4a3f814b /home/smarton/fasth3/data/t1424/tree-74d30a3909cd; do
  N=$(basename $T)
  (cd $D/noise && PYTHONPATH=$T:$B/ttnn:$B/tools python $P/t1440/noise1440.py $N '[1,2,2]' > $D/noise/$N.log 2>&1)
  echo "$N rc=$? $(grep -c NOISE1440 $D/noise/$N.log)"
done
