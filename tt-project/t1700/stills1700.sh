#!/bin/bash
# stills of the look videos for the by-eye read (frames 8 24 60 120 180 235 of the page video; 120 and 235 of absdiff)
set -u
cd /home/smarton/fasth3/data/t1700/post || exit 1
for pair in fl1700a-lofi-56-vs-fl1700a-stock fl1700b-lr23-vs-fl1700a-stock fl1700b-lr23-lofi-56-vs-fl1700a-stock; do
  d=$pair/look; mkdir -p $d/stills
  for s in 44 42 43; do
    for n in 8 24 60 120 180 235; do
      [ -s $d/stills/s$s-page-f$n.jpg ] || ffmpeg -v error -y -i $d/mos-n243-fx-t-s$s-page.mp4 -vf "select=eq(n\,$n)" -vframes 1 -q:v 2 $d/stills/s$s-page-f$n.jpg
    done
    for n in 120 235; do
      [ -s $d/stills/s$s-absdiff-f$n.jpg ] || ffmpeg -v error -y -i $d/mos-n243-fx-t-s$s-absdiff.mp4 -vf "select=eq(n\,$n)" -vframes 1 -q:v 2 $d/stills/s$s-absdiff-f$n.jpg
    done
  done
  ls $d/stills | wc -l
done
