#!/bin/bash
# pair1123.sh <left.mp4> <left label> <right.mp4> <right label> <out.mp4> [<x>:<y>]
# The playable side-by-side pair RULE.txt of task #1123 asks for: reference left, arm right, each 640 px wide under
# its label bar (1280x394), x264 veryfast crf 17, the right clip's sound. With <x>:<y> the two halves are instead the
# same unscaled 640x366 window of each clip at that corner (native pixels: a half-size pair hides fine shimmer).
# Host CPU only, through fasth3-cpu (cores 16-23, one process of this task at a time). A rerun skips what is there.
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project
F=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf
export TTP_TASK_ID=${TTP_TASK_ID:-1123}
l=$1; ll=$2; r=$3; rl=$4; out=$5; at=${6:-}
[ -s "$l" ] && [ -s "$r" ] || { echo "pair1123: a clip is missing ($l, $r)" >&2; exit 3; }
[ -s "$out" ] && { echo "pair1123: kept $out"; exit 0; }
case "$ll$rl" in *"'"*|*:*|*%*) echo "pair1123: a label holds a quote, colon or percent sign" >&2; exit 2 ;; esac
if [ -n "$at" ]; then cut="crop=640:366:${at%%:*}:${at##*:}"; else cut="scale=640:366"; fi
box="pad=640:394:0:28:black,drawtext=fontfile=$F:x=8:y=6:fontsize=14:fontcolor=white:text"
cd "$(dirname "$out")"
$P/harness/bin/fasth3-cpu /usr/bin/ffmpeg -v error -y -i "$l" -i "$r" -filter_complex \
  "[0:v]$cut,$box='$ll'[a];[1:v]$cut,$box='$rl'[b];[a][b]hstack=inputs=2[v]" \
  -map "[v]" -map 1:a? -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -c:a copy -threads 4 -f mp4 "$out.tmp"
mv "$out.tmp" "$out"
echo "pair1123: $out ($(/usr/bin/ffprobe -v error -select_streams v:0 -show_entries stream=width,height,nb_frames -of csv=p=0 "$out"))"
