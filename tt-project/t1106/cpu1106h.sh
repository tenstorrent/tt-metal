#!/bin/bash
# t1106 CPU worker for the like-for-like alley row: the export of job 994's host-swapped clip (t1094/export1094.py,
# unchanged: x264 veryfast crf 17 yuv420p, no sharpen, with the sound), then m1106h.py. One process tree under fasth3-cpu:
#   ttp detach cpu1106h -- tt-project/harness/bin/fasth3-cpu bash tt-project/t1106/cpu1106h.sh
# Ends with its exit code in cpu1106h.done.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1106; D=$P/t1106
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
O=$R/out/land-v1tm025   # a link to the job's folder: the export names its files by this folder's name
C=v1tm025-2ph-1024-fl-ca-s6
M=$D/cpu1106h.done; rm -f $M
[ -e $O ] || ln -s $R/land $O
if [ ! -s $R/exports/$C.mp4 ]; then
  $PY -I $P/t1094/export1094.py $O $R/exports >> $D/cpu1106h.log 2>&1 || { echo 24 > $M; exit 24; }
  [ -s $R/exports/$C.mp4 ] || { echo 24 > $M; exit 24; }
fi
$PY $D/m1106h.py >> $D/cpu1106h.log 2>&1; rc=$?
echo $rc > $M; exit $rc
