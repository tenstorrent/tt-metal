#!/bin/bash
cd /home/smarton/fasth3/data/t1513/A
[ "$(ls frames | wc -l)" = 107 ] || rsync -a yyz2-d35u08:/mnt/raid/smarton/fasth3-t1513/out/A-s44/frames . || exit 1
TTP_TASK_ID=1513 /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu ffmpeg -v error -y -threads 4 -framerate 24 -i frames/%04d.png -an -c:v libx264 -preset veryfast -crf 17 -x264-params mbtree=0 -pix_fmt yuv420p -r 24 A.tmp.mp4 </dev/null && mv A.tmp.mp4 A-s44.mp4
