#!/bin/bash
# sbs1644.sh: 1280 px pairs of the portrait cells for seeds 42 and 43 (task 1622's tools/sbs1280.sh with a seed):
# OFF left, ON right, labelled, 640x1120 a column, one encode from the raw exports of qual1644.sh.
# Writes <people's folder>/s<seed>/<cell>-off-on-1280.mp4; skips a pair that is there or whose raw exports are not.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
P0=/home/smarton/fasth3/private/flash/firstlast-rung-shapes
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
for s in 42 43; do
    P=$P0/s$s
    for c in fl10-768x1344 fl15-768x1344; do
        [ -s "$P/$c-off-on-1280.mp4" ] && { echo "SBS $c s$s there"; continue; }
        off=$(ls $P/flashoff-t1644-$c-*-raw.mp4 2>/dev/null | head -1); on=$(ls $P/flashon-t1644-$c-*-raw.mp4 2>/dev/null | head -1)
        [ -n "$off" ] && [ -n "$on" ] || { echo "SBS $c s$s: raw exports missing"; continue; }
        rung="77824 against 82688"; [ "${c%%-*}" = fl15 ] && rung="113664 against 120320"
        lab="fontfile=$FONT:fontcolor=white:x=8:y=8:fontsize=20"
        $T/harness/bin/fasth3-cpu ffmpeg -v error -y -threads 4 -i "$off" -i "$on" -filter_complex \
            "[0:v]scale=640:1120:flags=lanczos,pad=640:1156:0:36:black,drawtext=text='OFF  table floor 0  $c seed $s':$lab[a];[1:v]scale=640:1120:flags=lanczos,pad=640:1156:0:36:black,drawtext=text='ON  as served (rung $rung)':$lab[b];[a][b]hstack=inputs=2" \
            $X264 -an "$P/$c-off-on-1280.tmp.mp4" && mv "$P/$c-off-on-1280.tmp.mp4" "$P/$c-off-on-1280.mp4" && echo "SBS $c s$s ok"
    done
done
