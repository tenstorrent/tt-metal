#!/bin/bash
# enc2011.sh <arm>:<seed> ...: the encode VBench reads, from the lossless frames and the pipeline's wav
# (libx264 crf 17, aac 192k, 1344x768 at 24 fps), to the private folder's encodes/. One clip at a time.
set -u
Q=/home/smarton/fasth3/data/t2011/out
P=/home/smarton/fasth3/private/flash-sparse-schedule/encodes
mkdir -p "$P"
for c in "$@"; do
  arm=${c%%:*}; seed=${c##*:}
  d=$Q/$arm/s$seed
  [ -f "$d/done" ] || { echo "enc2011: $c has no finished render"; continue; }
  [ -s "$P/$arm-s$seed.mp4" ] && { echo "enc2011: $arm-s$seed.mp4 exists"; continue; }
  /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu ffmpeg -v error -y -f rawvideo -pix_fmt yuv420p \
    -s 1344x768 -r 24 -i "$d/frames.yuv" -i "$d/audio.wav" -c:v libx264 -crf 17 -pix_fmt yuv420p -c:a aac -b:a 192k \
    -shortest "$P/$arm-s$seed.mp4.tmp.mp4" && mv "$P/$arm-s$seed.mp4.tmp.mp4" "$P/$arm-s$seed.mp4" \
    && echo "enc2011: $arm-s$seed.mp4 $(stat -c %s "$P/$arm-s$seed.mp4") bytes"
done
