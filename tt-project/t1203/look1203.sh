#!/bin/bash
# look1203.sh: difference tiles at the joins of both chains (task #1203), from the difference videos measure1203.py
# wrote. Per join and reading one sheet X/stills/cmp-<raw|pin>-join<k>-difftile.png: top row LightX2V, bottom row
# h3-10eros; columns = |frame - previous frame| x 8 for clip k frame 242, then clip k+1 frames 0 (the join), 1, 2, 4, 8.
# Run through fasth3-cpu.
X=/home/smarton/fasth3/private/lightx2v-served/chain4
S="select='eq(n\,24)+eq(n\,25)+eq(n\,26)+eq(n\,27)+eq(n\,29)+eq(n\,33)',crop=1344:768:0:768,scale=672:384,tile=6x1"
for r in raw pin; do
  for k in 1 2 3; do
    ffmpeg -v error -y -threads 4 -i $X/diff/lx-$r-join$k-diff-slow4x.mp4 -i $X/diff/er-$r-join$k-diff-slow4x.mp4 \
      -filter_complex "[0:v]$S[a];[1:v]$S[b];[a][b]vstack" -frames:v 1 $X/stills/cmp-$r-join$k-difftile.png || exit 1
  done
done
ls -la $X/stills/cmp-*-difftile.png
