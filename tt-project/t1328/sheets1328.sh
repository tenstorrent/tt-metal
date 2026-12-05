#!/bin/bash
# Task 1328, decision of 07:25 PST 12-05: sheets of frames 0-11 for the four seeds line D5 (e) counts as a pose jump
# (45, 47, 48, 50): served clip on top, 3 small + 1 full Euler below, from task 1324's kept clips (read only).
#   sheets1328.sh <result folder>         run through harness/bin/fasth3-cpu
# Writes <result>/sheets/pose-s<S>.jpg (subject box x 128-544, y 288-672, frames 0-11, 6 a row) and
# <result>/sheets/look-s<S>.jpg (head window of task 1317 with a 32 px margin at 2x, frames 0-3; two fixed
# horizontal lines per tile so a sink shows against them).
set -u
R=${1:?result folder}
SRC=/home/smarton/fasth3/private/head-dip-rate/clips
mkdir -p "$R/sheets"
lab() { echo "drawtext=text='$1':x=6:y=6:fontsize=16:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=3"; }
for s in 45 47 48 50; do
  a="$SRC/srv-ex4fl-10-f4-eu-s$s.mp4"; b="$SRC/srv-ex4fl-10-f3r1-2e-s$s.mp4"
  [ -s "$a" ] && [ -s "$b" ] || { echo "sheets: missing clip of seed $s" >&2; exit 1; }
  if [ ! -s "$R/sheets/pose-s$s.jpg" ]; then
    ffmpeg -v error -y -threads 4 -i "$a" -i "$b" -filter_complex "
      [0:v]select='lt(n,12)',crop=416:384:128:288,drawtext=text='served %{n}':x=6:y=6:fontsize=16:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=3,tile=6x2[s];
      [1:v]select='lt(n,12)',crop=416:384:128:288,drawtext=text='3+1 Euler %{n}':x=6:y=6:fontsize=16:fontcolor=yellow:box=1:boxcolor=black@0.6:boxborderw=3,tile=6x2[c];
      [s][c]vstack" -frames:v 1 -q:v 2 "$R/sheets/pose-s$s.jpg.tmp.jpg" && mv "$R/sheets/pose-s$s.jpg.tmp.jpg" "$R/sheets/pose-s$s.jpg" || exit 1
  fi
  if [ ! -s "$R/sheets/look-s$s.jpg" ]; then
    ffmpeg -v error -y -threads 4 -i "$a" -i "$b" -filter_complex "
      [0:v]select='lt(n,4)',crop=288:272:208:296,scale=576:544:flags=lanczos,drawbox=x=0:y=150:w=iw:h=1:color=red@0.8:t=fill,drawbox=x=0:y=330:w=iw:h=1:color=red@0.8:t=fill,drawtext=text='served %{n}':x=6:y=6:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=3,tile=4x1[s];
      [1:v]select='lt(n,4)',crop=288:272:208:296,scale=576:544:flags=lanczos,drawbox=x=0:y=150:w=iw:h=1:color=red@0.8:t=fill,drawbox=x=0:y=330:w=iw:h=1:color=red@0.8:t=fill,drawtext=text='3+1 Euler %{n}':x=6:y=6:fontsize=20:fontcolor=yellow:box=1:boxcolor=black@0.6:boxborderw=3,tile=4x1[c];
      [s][c]vstack" -frames:v 1 -q:v 3 "$R/sheets/look-s$s.jpg.tmp.jpg" && mv "$R/sheets/look-s$s.jpg.tmp.jpg" "$R/sheets/look-s$s.jpg" || exit 1
  fi
  echo "sheets: seed $s done"
done
