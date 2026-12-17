#!/bin/bash
# Export check (task 2075): the same raw frames through x264 at several export settings, decoded back and measured
# with phase17.py.  Use: enc2075.sh <clip.yuv> <tag> <preset[+tune]:crf> [...]   (output: out/enc/)
# X264P=<x264-params> adds them to every arm (the arm's files then carry the suffix -<params>).
set -u
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=/home/smarton/fasth3/data/t2075/out/enc
mkdir -p "$OUT"
clip=$1; tag=$2; shift 2
for pc in "$@"; do
  p=${pc%%:*}; c=${pc##*:}; o="$OUT/$tag-$p-crf$c${X264P:+-$X264P}"
  [ -s "$o.txt" ] && { cat "$o.txt"; continue; }
  tune=(); [ "$p" != "${p%+*}" ] && tune=(-tune "${p#*+}")
  [ -n "${X264P:-}" ] && tune+=(-x264-params "$X264P")
  ffmpeg -v error -y -f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24 -i "$clip" -an -c:v libx264 -preset "${p%+*}" "${tune[@]}" -crf "$c" \
    -pix_fmt yuv420p -threads 4 "$o.mp4" || { echo "encode failed: $o"; continue; }
  ffmpeg -v error -y -i "$o.mp4" -f rawvideo -pix_fmt yuv420p "$o.dec.yuv" || { echo "decode failed: $o"; continue; }
  { echo "$tag $p crf $c ${X264P:-}: $(stat -c %s "$o.mp4") bytes"; "$PY" "$HERE/phase17.py" --brief "$o.dec.yuv"; } > "$o.txt.tmp" 2>&1
  mv "$o.txt.tmp" "$o.txt"; rm -f "$o.dec.yuv"; cat "$o.txt"
done
