#!/bin/bash
# m44c.sh: seed 44's 15 s pair once more on the mp4 basis (m44b found m44's failed log and did not start the job again;
# cpu1603.sh now starts a job again unless its log ended with rc=0), then the seed-44 means.
cd /home/smarton/fasth3/tt-metal || exit 2
export CPU1603_SRC=mp4 CPU1603_RES=res-mp4 CPU1603_DST=/home/smarton/fasth3/private/flash/text-rung-shapes/t1603-mp4
rc=0
bash tt-project/t1603/cpu1603.sh flashon-t1584-15 flashoff-t1584-15 mos-z768x1344-n362-f6-t-s44 mos-z1536x672-n362-f6-t-s44 || rc=1
python3 -I tt-project/t1603/means1603.py $CPU1603_DST > $CPU1603_DST/means-s44.txt 2>&1 || true
echo "M44C DONE rc=$rc"; exit $rc
