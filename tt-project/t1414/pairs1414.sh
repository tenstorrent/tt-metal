#!/bin/bash
# t1414 pairs: left clip | right clip (whole frame, each 640x366), and under each its frame-difference video
# (|frame n - frame n-1| of luma, x8). Seed 44 clips of the S3 set (raw mp4 source, second encode).
# No arm passed the rule; these are the nearest arms, for a human look.
# usage: tt-project/harness/bin/fasth3-cpu bash tt-project/t1414/pairs1414.sh
set -u
D=/home/smarton/fasth3/data/t1414/s44
P=/home/smarton/fasth3/private/blur-olderos/poststep/pairs
F=/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf
mkdir -p "$P"
dt() { echo "drawtext=fontfile=$F:text='$1':x=8:y=8:fontsize=16:fontcolor=white:box=1:boxcolor=black@0.6"; }
pair() { # left right left-label right-label out
  local a=$1 b=$2 la=$3 lb=$4 out=$5
  [ -s "$P/$out" ] && { echo "have $out"; return 0; }
  ffmpeg -v error -y -threads 4 -filter_threads 4 -i "$D/$a.mp4" -i "$D/$b.mp4" -an -filter_complex "
[0:v]split=2[a0][a1];[1:v]split=2[b0][b1];
[a0]scale=640:366:flags=lanczos,$(dt "$la")[ta];
[b0]scale=640:366:flags=lanczos,$(dt "$lb")[tb];
[a1]scale=1344:768:flags=lanczos,format=gray,tblend=all_mode=difference,lutyuv=y=val*8,scale=640:366:flags=lanczos,format=yuv420p,$(dt "$la, frame difference x8")[da];
[b1]scale=1344:768:flags=lanczos,format=gray,tblend=all_mode=difference,lutyuv=y=val*8,scale=640:366:flags=lanczos,format=yuv420p,$(dt "$lb, frame difference x8")[db];
[ta][tb]hstack=inputs=2[t];[da][db]hstack=inputs=2[d];[t][d]vstack=inputs=2:shortest=1" \
    -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -r 24 -threads 4 "$P/$out.tmp.mp4" \
    && mv "$P/$out.tmp.mp4" "$P/$out" && echo "made $out $(stat -c %s "$P/$out") bytes"
}
pair K A2  "control (no filter) s44"       "A2 x1.2 + cas 0.67 s44"        pair-K-A2-s44.mp4
pair K HC  "control (no filter) s44"       "HC hqdn3d then cas 0.67 s44"   pair-K-HC-s44.mp4
pair H HC  "H hqdn3d (serving today) s44"  "HC hqdn3d then cas 0.67 s44"   pair-H-HC-s44.mp4
