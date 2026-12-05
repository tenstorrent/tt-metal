#!/bin/bash
# Task 1360: playable same-noise pairs for the arms that missed the rule (left = two passes 8+3 as served).
# From the lossless frames, x264 veryfast crf 17 mbtree=0 (the export line). Run through fasth3-cpu.
set -u
D=/home/smarton/fasth3/data/t1360/out/v1t
O=/home/smarton/fasth3/private/erosmax-wobble-seeds/pairs
IN="-f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24"
ENC="-c:v libx264 -preset veryfast -crf 17 -x264-params mbtree=0 -pix_fmt yuv420p -threads 4"
lab() { echo "drawtext=text='$1':x=12:y=12:fontsize=30:fontcolor=white:box=1:boxcolor=black@0.6"; }
pair() { # name left right leftlabel rightlabel
  local n=$1 a=$D/$2.yuv b=$D/$3.yuv la=$4 lb=$5
  [ -s "$O/$n.full.mp4" ] || ffmpeg -hide_banner -loglevel error -y $IN -i "$a" $IN -i "$b" \
    -filter_complex "[0:v]$(lab "$la")[l];[1:v]$(lab "$lb")[r];[l][r]hstack" $ENC "$O/$n.full.mp4" || return 1
  [ -s "$O/$n.sign4x.mp4" ] || ffmpeg -hide_banner -loglevel error -y $IN -i "$a" $IN -i "$b" \
    -filter_complex "[0:v]crop=192:192:1150:300,scale=768:768:flags=neighbor,$(lab "$la")[l];[1:v]crop=192:192:1150:300,scale=768:768:flags=neighbor,$(lab "$lb")[r];[l][r]hstack" $ENC "$O/$n.sign4x.mp4" || return 1
  echo "PAIR $n ok"
}
rc=0
pair s44-8+3-vs-refine0.2 v1t-ex4fl-10-f8-2p-s44 v1t-ex4fl-10-f8d20-2p-s44 "8+3 as served" "8+3 refine start 0.2" || rc=1
pair s44-8+3-vs-12+3 v1t-ex4fl-10-f8-2p-s44 v1t-ex4fl-10-f12-2p-s44 "8+3 as served" "12+3" || rc=1
pair s42-8+3-vs-12+3 v1t-ex4fl-10-f8-2p-s42 v1t-ex4fl-10-f12-2p-s42 "8+3 as served" "12+3" || rc=1
echo "PAIRS-DONE rc=$rc"
exit $rc
