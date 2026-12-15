#!/bin/bash
# Task 1927: difference videos of every export (task 1923's form, diff1923.sh: frame minus the frame before,
# absolute per colour channel, times 8; libx264 veryfast crf 17, serving's x264-params, 24 fps).
# Project host, CPU, under fasth3-cpu. A video that exists is kept.
#   diff1927.sh <clips folder> <out folder>
set -u
D=$1; O=$2; mkdir -p "$O"
X='colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0'
L="lutrgb=r='clip(val*8,0,255)':g='clip(val*8,0,255)':b='clip(val*8,0,255)'"
n=0
for f in "$D"/a-s4?-???.mp4 "$D"/b-s4?-???.mp4; do
  b=$(basename "$f" .mp4)
  if [ ! -s "$O/$b-diff.mp4" ]; then
    ffmpeg -nostdin -loglevel error -y -threads 4 -i "$f" -vf "format=gbrp,tblend=all_mode=difference,$L,tpad=start=1:start_mode=clone,setpts=N/(24*TB),format=yuv420p" \
      -r 24 -c:v libx264 -preset veryfast -crf 17 -x264-params "$X" -an "$O/$b-diff.tmp.mp4" && mv "$O/$b-diff.tmp.mp4" "$O/$b-diff.mp4" || { echo "T1927 DIFF FAIL $b"; continue; }
  fi
  n=$((n+1))
done
echo "T1927 DIFF done $n at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
