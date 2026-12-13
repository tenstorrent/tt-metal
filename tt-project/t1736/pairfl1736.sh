#!/bin/bash
# task 1736: a labelled side-by-side (stock left, arm right) of two exported clips, the stock clip's sound kept.
# usage: pairfl1736.sh <arm> <case> <seed> <arm text> <out name>     run through tt-project/harness/bin/fasth3-cpu
set -eu
D=/home/smarton/fasth3/data/flash-sol/out
L=/home/smarton/fasth3/private/flash-sol/pairs
a=$D/fl1736-stock/fl1736-stock-$2-s$3.mp4
b=$D/fl1736-$1/fl1736-$1-$2-s$3.mp4
test -s "$a" && test -s "$b"
mkdir -p "$L"
dt="fontsize=34:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=8:x=20:y=20"
ffmpeg -hide_banner -loglevel error -y -i "$a" -i "$b" -filter_complex \
  "[0:v]drawtext=text='stock':$dt[l];[1:v]drawtext=text='$4':$dt[r];[l][r]hstack=inputs=2[v]" \
  -map "[v]" -map "0:a?" -c:v libx264 -crf 15 -preset fast -pix_fmt yuv420p -c:a copy "$L/$5.tmp.mp4"
mv "$L/$5.tmp.mp4" "$L/$5.mp4"
echo "PAIR $L/$5.mp4 $(stat -c %s "$L/$5.mp4") bytes"
