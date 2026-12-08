#!/bin/bash
# Task 1508: full-frame sheets for the by-eye read (R7). One sheet per pair video: frames 0, 8, 120, 242
# stacked top to bottom; in each row the left half is the pair's left clip and the right half the arm.
# Run as: tt-project/harness/bin/fasth3-cpu tt-project/t1508/frames1508.sh
set -u
R=/home/smarton/fasth3/private/eros-adapters/round2
mkdir -p "$R/look/frames"
rc=0
for p in "$R"/pairs/*.mp4; do
  b=$(basename "$p" .mp4)
  o="$R/look/frames/$b-f0-8-120-242.jpg"
  [ -s "$o" ] && continue
  ffmpeg -v error -y -i "$p" -vf "select='eq(n\,0)+eq(n\,8)+eq(n\,120)+eq(n\,242)',tile=1x4" -frames:v 1 -q:v 3 "$o.tmp.jpg" </dev/null \
    && mv "$o.tmp.jpg" "$o" || { echo "FAILED $b"; rc=1; }
done
ls "$R/look/frames" | wc -l
exit $rc
