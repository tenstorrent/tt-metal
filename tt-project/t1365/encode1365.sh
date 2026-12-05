#!/bin/bash
# Task 1365, rule 7: re-encode one of our own clips with a reference's settings, in the scratch folder.
# A = the reference's settings (crf), B = the same in average-bitrate mode at the reference's mean video bitrate.
# usage: encode1365.sh console|chili SRC.mp4 OUTBASE KBIT   (run through harness/bin/fasth3-cpu)
set -e
kind=$1 src=$2 out=$3 kbit=$4
case $kind in
  console) opts="-preset superfast -tune film"; crf=23 ;;
  chili) opts="-preset faster -tune zerolatency -x264-params slices=8"; crf=17 ;;
  *) echo "kind?"; exit 2 ;;
esac
ffmpeg -v error -y -threads 4 -i "$src" -vsync 0 -an -c:v libx264 $opts -crf $crf -pix_fmt yuv420p -threads 4 "$out-A.mp4"
ffmpeg -v error -y -threads 4 -i "$src" -vsync 0 -an -c:v libx264 $opts -b:v "${kbit}k" -pix_fmt yuv420p -threads 4 "$out-B.mp4"
for f in "$out-A.mp4" "$out-B.mp4"; do
  echo "ENC $f $(head -c 4000000 "$f" | strings -n 20 | grep -m1 'x264 - core' | cut -c1-900)"
done
echo ENCODE-DONE
