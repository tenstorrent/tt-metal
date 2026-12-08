#!/bin/bash
# Task 1526, run 5857: line 9 stills at full size: flashoff on top, flashon below (1344x1536), 7 frames a clip.
#   fasth3-cpu bash scratch/look1526v.sh
set -e
R=/home/smarton/fasth3/data/t1526/post
O=$R/look9; mkdir -p $O
for sc in mo:mos:"44 42 43" sc1:sc1s:"43 44 45"; do
  s=${sc%%:*}; rest=${sc#*:}; pre=${rest%%:*}; seeds=${rest#*:}
  L=$R/flashon-$s-vs-flashoff-$s/look
  for seed in $seeds; do
    c=$pre-n362-f6-t-s$seed
    for f in 4 60 120 180 240 300 361; do
      [ -e $O/$s-s$seed-stack-f$f.jpg ] || ffmpeg -v error -threads 2 -i $L/$c-flashoff-$s-left-flashon-$s-right.mp4 \
        -filter_complex "[0:v]select=eq(n\,$f),split[a][b];[a]crop=1344:768:0:0[l];[b]crop=1344:768:1344:0[r];[l][r]vstack" \
        -frames:v 1 -q:v 2 $O/$s-s$seed-stack-f$f.jpg
    done
  done
done
ls $O | grep -c stack
