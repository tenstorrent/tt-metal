#!/bin/bash
# Task 1526, run 5857: stills for the line 9 look. For each seed of both scenes: 8 frames of the pair
# (flashoff left, flashon right) at full size, and 3 frames of each clip's own frame-step video (x8), as JPEG.
#   fasth3-cpu bash scratch/look1526.sh
set -e
R=/home/smarton/fasth3/data/t1526/post
O=$R/look9; mkdir -p $O
for sc in mo:mos:"44 42 43" sc1:sc1s:"43 44 45"; do
  s=${sc%%:*}; rest=${sc#*:}; pre=${rest%%:*}; seeds=${rest#*:}
  L=$R/flashon-$s-vs-flashoff-$s/look
  for seed in $seeds; do
    c=$pre-n362-f6-t-s$seed
    for f in 4 60 120 180 240 300 340 361; do
      [ -e $O/$s-s$seed-pair-f$f.jpg ] || ffmpeg -v error -threads 2 -i $L/$c-flashoff-$s-left-flashon-$s-right.mp4 \
        -vf "select=eq(n\,$f)" -frames:v 1 -q:v 3 $O/$s-s$seed-pair-f$f.jpg
    done
    for f in 100 101 200; do
      [ -e $O/$s-s$seed-steps-f$f.jpg ] || ffmpeg -v error -threads 2 -i $L/flashoff-$s-$c-diff.mp4 -i $L/flashon-$s-$c-diff.mp4 \
        -filter_complex "[0:v]select=eq(n\,$f)[a];[1:v]select=eq(n\,$f)[b];[a][b]hstack" -frames:v 1 -q:v 3 $O/$s-s$seed-steps-f$f.jpg
    done
  done
done
ls $O | wc -l
