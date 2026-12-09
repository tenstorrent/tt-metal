#!/bin/bash
# m44b.sh: after m44 has ended, seed 44's 15 s pair once more on the mp4 basis (m44's first job ran before job1603.sh
# gave the fresh copies an older time, so look1603.sh skipped both tokens), then the means so far.
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/6055
while [ ! -e $R/cpu1603-m44.rc ]; do sleep 20; done
cd /home/smarton/fasth3/tt-metal || exit 2
export CPU1603_SRC=mp4 CPU1603_RES=res-mp4 CPU1603_DST=/home/smarton/fasth3/private/flash/text-rung-shapes/t1603-mp4
rc=0
bash tt-project/t1603/cpu1603.sh flashon-t1584-15 flashoff-t1584-15 mos-z768x1344-n362-f6-t-s44 mos-z1536x672-n362-f6-t-s44 || rc=1
python3 -I tt-project/t1603/means1603.py $CPU1603_DST > $CPU1603_DST/means-s44.txt 2>&1 || true
echo "M44B DONE rc=$rc"; exit $rc
