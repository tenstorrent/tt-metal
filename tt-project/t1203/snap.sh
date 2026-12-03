#!/bin/bash
# snap.sh <clip label: lxhc|erd> <arm: lx|er>: hedgehog crop of frames 0..15 of each chain clip as an 8x2 tile,
# X/stills/<arm>-snap-k<k>-hedgehog-f0-15.png (task #1203: the pose flip early in a clip). Run through fasth3-cpu.
X=/home/smarton/fasth3/private/lightx2v-served/chain4
for k in 1 2 3 4; do
  ffmpeg -v error -y -i $X/$1-ex4s-n243-f4-e-s44-k$k.mp4 -vf "select='between(n\,0\,15)',crop=384:352:160:330,drawtext=text='%{n}':x=4:y=4:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.6,tile=8x2" -frames:v 1 $X/stills/$2-snap-k$k-hedgehog-f0-15.png
done
