#!/bin/bash
# m44.sh: seed 44's eight clips of task 1584 measured on the mp4 basis on yyz2-c31u02 (15 s pair, then 14 s pair).
cd /home/smarton/fasth3/tt-metal || exit 2
export CPU1603_SRC=mp4 CPU1603_RES=res-mp4 CPU1603_DST=/home/smarton/fasth3/private/flash/text-rung-shapes/t1603-mp4
rc=0
bash tt-project/t1603/cpu1603.sh flashon-t1584-15 flashoff-t1584-15 mos-z768x1344-n362-f6-t-s44 mos-z1536x672-n362-f6-t-s44 || rc=1
bash tt-project/t1603/cpu1603.sh flashon-t1584-14 flashoff-t1584-14 mos-n345-f6-t-s44 mos-z768x1344-n345-f6-t-s44 || rc=1
echo "M44 DONE rc=$rc"; exit $rc
