#!/bin/bash
# t1099: one sheet a clip, 5 frames spread over the middle of the clip (25, 37.5, 50, 62.5 and 75 % of its frames),
# side by side, 480 px wide each, its place 0-4 burnt in (the echoed line names the frame numbers). Reads the clip
# only; writes <out.jpg>.
# Usage: fasth3-cpu sheet.sh <clip.mp4> <out.jpg>
set -euo pipefail
IN=${1:?clip}; OUT=${2:?out.jpg}
N=$(ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets -of csv=p=0 "$IN")
[ "$N" -ge 20 ] || { echo "[t1099] $IN: $N frames"; exit 3; }
SEL=""; LIST=""
for p in 250 375 500 625 750; do f=$((N * p / 1000)); SEL="${SEL}${SEL:++}eq(n\,$f)"; LIST="$LIST $f"; done
TMP=$(mktemp "${OUT%.jpg}.XXXXXX.jpg")
ffmpeg -nostdin -v error -threads 2 -y -i "$IN" -an \
  -vf "select='$SEL',scale=480:-2,drawtext=text='%{n}':x=8:y=8:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.6,tile=5x1" \
  -vsync vfr -frames:v 1 -q:v 3 "$TMP"
chmod 644 "$TMP"; mv "$TMP" "$OUT"
echo "$(basename "$OUT") frames$LIST of $N from $IN"
