#!/bin/bash
# Task 2055: motion sheets for the look, from the pair videos and the raw clips of job j1.
#   look2055.sh   (run as one process through tt-project/harness/bin/fasth3-cpu)
# Per arm and seed, in PAIRS/t2055-<arm>/sheets/:
#   <arm>-s<seed>-head.png  frames 0-8 of the side-by-side pair (8 + 3 left, arm right), 3 x 3, row by row
#   <arm>-s<seed>-face.png  face crops (288x304 at 696,68 of the 1344x768 clip) at frames 15, 30, ... 240:
#                           rows 1-2 the 8 + 3 clip, rows 3-4 the arm's clip, 8 frames a row
set -u
Q=${Q:-/home/smarton/fasth3/data/t2055}; P=${P:-/home/smarton/fasth3/private/fast-recipes-table}
for a in fast31a fast32a fast32r; do
  mkdir -p "$P/t2055-$a/sheets"
  for s in 42 43 44; do
    o="$P/t2055-$a/sheets/$a-s$s"
    [ -s "$o-head.png" ] || ffmpeg -v error -y -threads 2 -i "$P/t2055-$a/$a-s$s.mp4" \
      -vf "select='lt(n,9)',scale=960:-1,tile=3x3" -frames:v 1 "$o-head.png" </dev/null || echo "FAIL head $a $s"
    f="select='not(mod(n,15))*gte(n,15)',crop=288:304:696:68,tile=8x2"
    [ -s "$o-face.png" ] || ffmpeg -v error -y -threads 2 -i "$Q/out/j1/clip-srv-s$s.mp4" -i "$Q/out/j1/clip-$a-s$s.mp4" \
      -filter_complex "[0:v]$f[x];[1:v]$f[y];[x][y]vstack" -frames:v 1 "$o-face.png" </dev/null || echo "FAIL face $a $s"
  done
done
ls "$P"/t2055-*/sheets/*.png | wc -l
