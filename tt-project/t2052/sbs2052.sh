#!/bin/bash
cd /home/smarton/fasth3/data/t2052/clips/voice
for s in 42 43 44 52; do
 ffmpeg -y -loglevel error -threads 4 -i voice-served-s$s.mp4 -i voice-pins-s$s.mp4 -filter_complex "[0:v]scale=640:-2,drawtext=text='as served s$s':x=8:y=8:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.6[a];[1:v]scale=640:-2,drawtext=text='balanced pins s$s':x=8:y=8:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.6[b];[a][b]hstack=inputs=2[v]" -map "[v]" -map 0:a? -c:v libx264 -preset veryfast -crf 23 -c:a aac /home/smarton/fasth3/private/flash-pins-voice/voice-s$s-served-left-pins-right.mp4
done
