#!/bin/bash
# Task #1396 part D, line b's look: the sign of the three l75 clips at 100% (crop 832x288 of the 1344x768 frame) and the
# whole frame at 50%, frames 0 / 121 / 242, one sheet a seed. CPU only (ffmpeg), run through fasth3-cpu.
set -u
R=/home/smarton/fasth3/private/blur-textonly/mystic-fullfile/l75
for s in 42 43 44; do
  c=$R/clips/v1nm025l75-ex4s-10-f4-2p-s$s-raw.mp4
  ffmpeg -v error -y -i "$c" -vf "select='eq(n,0)+eq(n,121)+eq(n,242)',crop=832:288:0:0,tile=1x3" -frames:v 1 -q:v 2 "$R/look/sign100-s$s-f0-121-242.jpg" </dev/null || echo "FAILED sign100 s$s"
  ffmpeg -v error -y -i "$c" -vf "select='eq(n,0)+eq(n,121)+eq(n,242)',scale=672:384,tile=1x3" -frames:v 1 -q:v 2 "$R/look/frame50-s$s-f0-121-242.jpg" </dev/null || echo "FAILED frame50 s$s"
done
echo look done
