#!/bin/bash
# Task 1418 page clips, CPU only: for each named clip in clips/ (name without .mp4) its frame-difference video
# (|frame - previous frame| per colour channel x 8, the relayer's filter) and the colour video with that diff video
# underneath (one file, 1344x1536), every file with the one encode of this task (x264 veryfast crf 17 mbtree=0).
#   page1418.sh <name>...     e.g. page1418.sh chili-s44-re served-s44-re mys-ex4-10-L-s44-raw
set -u
G=/home/smarton/fasth3/tt-metal; CPU=$G/tt-project/harness/bin/fasth3-cpu
R=/home/smarton/fasth3/private/mystic-chili; mkdir -p "$R/diff" "$R/page"
X264="colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0"
DIFF="format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p"
rc=0
for n in "$@"; do
  c=$R/clips/$n.mp4; b=${n%-raw}; d=$R/diff/$b-diff.mp4; s=$R/page/$b-stack.mp4
  [ -s "$c" ] || { echo "page1418: no clip $c"; rc=1; continue; }
  [ -s "$d" ] || { "$CPU" ffmpeg -y -loglevel error -threads 4 -i "$c" -vf "$DIFF" -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params "$X264" -an "$R/diff/$b-diff.tmp.mp4" </dev/null && mv "$R/diff/$b-diff.tmp.mp4" "$d" || { echo "page1418: FAILED diff $n"; rc=1; continue; }; }
  [ -s "$s" ] || { "$CPU" ffmpeg -y -loglevel error -threads 4 -i "$c" -i "$d" -filter_complex "[0:v][1:v]vstack=inputs=2,format=yuv420p" -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params "$X264" -an "$R/page/$b-stack.tmp.mp4" </dev/null && mv "$R/page/$b-stack.tmp.mp4" "$s" || { echo "page1418: FAILED stack $n"; rc=1; continue; }; }
  echo "page1418: $b diff and stack done"
done
exit $rc
