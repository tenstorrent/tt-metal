#!/bin/bash
# t1008: one full-resolution side-by-side strip per camera-motion pair of the two 6 s step-cache cells: frames 40, 95
# and 150 top to bottom, off (MINIMAX_H3_STEP_CACHE=0) left, default (the variable unset) right, unscaled.
#   bash tt-project/t1008/strip1008.sh     writes strip_<pair>.png into the sheet's cam-text/ and cam-image/
set -euo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; S=/home/smarton/fasth3/private/t932-stepcache-nt
for cell in d67148c10_f158:cam-text 4625c3e96_f158:cam-image; do
  E=/home/smarton/fasth3/data/t932/e2e/${cell%:*}; O=$S/${cell#*:}
  for off in $E/*_off.mp4; do
    pair=$(basename $off _off.mp4)
    [ -s $O/strip_$pair.png ] && continue
    $P/harness/bin/fasth3-cpu ffmpeg -nostdin -v error -y -threads 4 -i $off -i $E/${pair}_default.mp4 -filter_complex \
      "[0:v][1:v]hstack,select='eq(n,40)+eq(n,95)+eq(n,150)',tile=1x3" -frames:v 1 $O/strip_$pair.png.tmp.png
    mv $O/strip_$pair.png.tmp.png $O/strip_$pair.png
    echo "strip_$pair.png"
  done
done
