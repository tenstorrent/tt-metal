#!/bin/bash
echo "$0: STOP: yyz2-d30u08 is no longer ours (owner's word, 2026-12-15, message id 6290). This script names that box: give it a new box before it runs." >&2; exit 3
# fetch1895.sh: copies task 1895's records, logs, rows and delivered clips (mp4, as exported, untouched) from
# yyz2-d30u08 to blx04. Plain rsync reads over ssh, one at a time (the route is slow). The lossless frames stay on
# the box (376 MB a clip): their sha256 is in each clip's record. One pass per call.
D=/home/smarton/fasth3/data/flash-sol/a-fl-acceptance; K=/mnt/raid/smarton/fasth3-d30u08/t1895
E="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=15"
mkdir -p $D/clips $D/jobs $D/rows $D/rows-v2
timeout 240 rsync -a -e "$E" --exclude 'frames' --exclude '*.npy' --exclude 'noise' --exclude '*.mp4' yyz2-d30u08:$K/out/ $D/clips/ || echo "small pass rc $?"
timeout 240 rsync -a -e "$E" --exclude '*.yuv' yyz2-d30u08:$K/jobs/ $D/jobs/ || echo "jobs pass rc $?"
timeout 120 rsync -a -e "$E" yyz2-d30u08:$K/rows/ $D/rows/ || echo "rows pass rc $?"
timeout 120 rsync -a -e "$E" yyz2-d30u08:$K/rows-v2/ $D/rows-v2/ || echo "rows-v2 pass rc $?"   # rows by RULE-v2 (rows1895v2.sh)
timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 "cd $K/out && sha256sum */*.mp4 2> /dev/null" > $D/box-sha256.tmp 2> /dev/null && mv $D/box-sha256.tmp $D/box-sha256.txt
timeout 1200 rsync -a --partial -e "$E" --exclude 'frames' --exclude '*.npy' --exclude 'noise' yyz2-d30u08:$K/out/ $D/clips/ || echo "clips pass rc $?"
(cd $D/clips && sha256sum */*.mp4 2> /dev/null) | diff -q - $D/box-sha256.txt > /dev/null && echo "FETCH1895 $(ls $D/clips/*/*.mp4 2> /dev/null | wc -l) clips here, sha256 as on the box" || echo "FETCH1895 not whole yet: $(ls $D/clips/*/*.mp4 2> /dev/null | wc -l) clips here"
