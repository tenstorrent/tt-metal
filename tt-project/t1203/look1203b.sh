#!/bin/bash
# look1203b.sh: the static windows around the joins of both chains (task #1203), from the difference videos
# measure1203.py wrote (|frame - previous frame| x 8). Per join and reading one sheet
# X/stills/cmp-<raw|pin>-join<k>-leaves-before-after.png (and -sign-): rows = LightX2V before (clip k frames 231..242),
# LightX2V after (clip k+1 frames 1..12), h3-10eros before, h3-10eros after; 12 columns of the 192 px window.
# Run through fasth3-cpu.
X=/home/smarton/fasth3/private/lightx2v-served/chain4
for r in raw pin; do
  for k in 1 2 3; do
    for w in leaves:0:1038 sign:1150:1068; do
      n=${w%%:*}; xy=${w#*:}; x=${xy%%:*}; y=${xy#*:}
      B="select='between(n\,13\,24)',crop=192:192:$x:$y,tile=12x1"
      A="select='between(n\,26\,37)',crop=192:192:$x:$y,tile=12x1"
      ffmpeg -v error -y -threads 4 -i $X/diff/lx-$r-join$k-diff-slow4x.mp4 -i $X/diff/er-$r-join$k-diff-slow4x.mp4 \
        -filter_complex "[0:v]split[a0][a1];[1:v]split[b0][b1];[a0]$B[p];[a1]$A[q];[b0]$B[s];[b1]$A[t];[p][q][s][t]vstack=inputs=4" \
        -frames:v 1 $X/stills/cmp-$r-join$k-$n-before-after.png || exit 1
    done
  done
done
ls -la $X/stills/cmp-*-before-after.png
