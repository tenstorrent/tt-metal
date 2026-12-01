#!/bin/bash
# Full-size pairs of task 1094 (control left, two-pass right, 2688x768, labelled), x264 veryfast crf 17 from the two
# exported clips. For the look only: every number in TABLE.txt is read from the single clips, not from a pair.
# Run: tt-project/harness/bin/fasth3-cpu bash tt-project/t1094/pairs_full1094.sh
set -u
R=/home/smarton/fasth3/data/t1094; SD=/home/smarton/fasth3/private/streaming/shimmer-dense/clips
O=$R/measures/pairs-full; mkdir -p "$O"
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
t() { echo "drawtext=fontfile=$FONT:text='$1':x=16:y=16:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.6"; }
one() {  # id, case-seed, first-pass size
  for k in anchor dddd; do
    if [ $k = anchor ]; then c=$SD/anchor8-dense-$2.mp4; l="8 dense forwards one pass task 1066"; else c=$SD/dddd-1344-$2.mp4; l="dddd 4 dense forwards task 1086"; fi
    p=$O/$1.vs-$k.full.mp4; [ -s "$p" ] && continue
    /usr/bin/ffmpeg -v error -y -i "$c" -i "$R/exports/$1.mp4" -filter_complex \
      "[0:v]$(t "$l")[a];[1:v]$(t "two-pass $3 + upscaler + 3 lcm dense")[b];[a][b]hstack=inputs=2[v]" \
      -map "[v]" -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -threads 4 "$p.tmp.mp4" && mv "$p.tmp.mp4" "$p" || echo "pair $1 $k failed"
  done
}
one v1tm025-2p-046-fl-ca-s6 ca-s6 896x512
one v1tm025-2p-030-fl-ca-s6 ca-s6 736x416
one v1tm025-2p-046-fl-c4-s42 c4-s42 896x512
ls -la "$O"
