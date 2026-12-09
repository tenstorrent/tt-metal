#!/bin/bash
# Task 1622: the portrait pairs once more at 1280 px wide (OFF left, ON right, 640x1120 each, a label strip on top),
# from the two raw exports. The first pair file (<cell>-off-on.mp4) is 768 px wide with the difference strips.
set -u
P=/home/smarton/fasth3/private/flash/firstlast-rung-shapes
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
for c in fl10-768x1344 fl15-768x1344; do
  off=$(ls $P/flashoff-t1622-$c-*-raw.mp4); on=$(ls $P/flashon-t1622-$c-*-raw.mp4)
  rung="77824 against 82688"; [ "${c%%-*}" = fl15 ] && rung="113664 against 120320"
  lab="fontfile=$FONT:fontcolor=white:x=8:y=8:fontsize=20"
  ffmpeg -v error -y -threads 4 -i "$off" -i "$on" -filter_complex \
    "[0:v]scale=640:1120:flags=lanczos,pad=640:1156:0:36:black,drawtext=text='OFF  table floor 0  $c seed 44':$lab[a];[1:v]scale=640:1120:flags=lanczos,pad=640:1156:0:36:black,drawtext=text='ON  as served (rung $rung)':$lab[b];[a][b]hstack=inputs=2" \
    $X264 -an "$P/$c-off-on-1280.tmp.mp4" && mv "$P/$c-off-on-1280.tmp.mp4" "$P/$c-off-on-1280.mp4" && echo "SBS $c ok"
done
