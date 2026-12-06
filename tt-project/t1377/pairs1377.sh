#!/bin/bash
# Task 1377: playable same-noise pairs, left = the clip unfiltered (two passes 8+3 as served), right = the arm.
# From the lossless frames, x264 veryfast crf 17 mbtree=0. Run through fasth3-cpu. Resumes.
#   pairs1377.sh [ARM...]   default: every arm
set -u
U=/home/smarton/fasth3/data/t1360/out/v1t
D=/home/smarton/fasth3/data/t1377
O=/home/smarton/fasth3/private/erosmax-pulse-filter/pairs
IN="-f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24"
ENC="-c:v libx264 -preset veryfast -crf 17 -x264-params mbtree=0 -pix_fmt yuv420p -threads 4"
lab() { echo "drawtext=text='$1':x=12:y=12:fontsize=30:fontcolor=white:box=1:boxcolor=black@0.6"; }
crop() { echo "crop=192:192:$1,scale=768:768:flags=neighbor"; }
one() { # out left right leftlabel rightlabel filter-before-label
  [ -s "$1" ] && return 0
  ffmpeg -hide_banner -loglevel error -y $IN -i "$2" $IN -i "$3" \
    -filter_complex "[0:v]$6$(lab "$4")[l];[1:v]$6$(lab "$5")[r];[l][r]hstack$7" $ENC "$1.part.mp4" && mv "$1.part.mp4" "$1"
}
mkdir -p "$O"
rc=0
[ $# -gt 0 ] || set -- A25 A375 A50 C17 C25
for arm in "$@"; do
  for s in 42 43 44; do
    a=$U/v1t-ex4fl-10-f8-2p-s$s.yuv b=$D/v1t-ex4fl-10-f8-2p-s$s.$arm.yuv n=$O/s$s-unfiltered-vs-$arm
    one "$n.full.mp4" "$a" "$b" "unfiltered s$s" "$arm s$s" "" ",scale=1280:-2" || rc=1
    one "$n.sign4x.mp4" "$a" "$b" "unfiltered s$s" "$arm s$s" "$(crop 1150:300)," "" || rc=1
    one "$n.leaves4x.mp4" "$a" "$b" "unfiltered s$s" "$arm s$s" "$(crop 0:270)," "" || rc=1
    echo "PAIR s$s $arm rc=$rc"
  done
done
echo "PAIRS-DONE rc=$rc"
exit $rc
