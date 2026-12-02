#!/bin/bash
# t1108: for the user's own look. Per seed of an arm that has a served ltx-rt clip of the same request (the relayer's
# served-API clips, read only): a copy of that clip beside main's in clips/, and a labelled side-by-side pair in pairs/
# (served ltx-rt left, tt-metal main right, 1280 px wide, main's sound). A rerun skips what is there. Through fasth3-cpu.
#   pairs1108.sh <m025|v1t>
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project; CPU=$P/harness/bin/fasth3-cpu
F=/home/smarton/fasth3/private/fine-noise/main-vs-ltx-rt; S=/home/smarton/chat-run/drift2
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
L=${1:?label}
case $L in m025) SRC=mystic8d; NAME="Mystic 0.25, 8 forwards" ;; v1t) SRC=turbo8; NAME="10Eros-Max Turbo, 8 forwards" ;; *) echo "pairs1108: no served clip for $L"; exit 0 ;; esac
mkdir -p $F/pairs || exit 3
for s in 42 43 44; do
  a=$S/$SRC-ex4-i2v-10s_$s.mp4; b=$F/clips/main-$L-ex4-s$s.mp4; c=$F/clips/ltxrt-served-$L-ex4-s$s.mp4; o=$F/pairs/ex4-s$s-$L-ltxrt-served_left-main_right.mp4
  [ -e $a ] && [ -e $b ] || { echo "pairs1108: $L seed $s: a clip is missing"; continue; }
  [ -e $c ] || { cp $a $c.tmp && mv $c.tmp $c; }
  [ -e $o ] && continue
  $CPU /usr/bin/ffmpeg -hide_banner -loglevel error -y -i $a -i $b -filter_complex \
    "[0:v]scale=640:-2,drawtext=fontfile=$FONT:text='ltx-rt served, $NAME, seed $s':x=8:y=8:fontsize=16:fontcolor=white:box=1:boxcolor=black@0.6[l];[1:v]scale=640:-2,drawtext=fontfile=$FONT:text='tt-metal main, $NAME, seed $s':x=8:y=8:fontsize=16:fontcolor=white:box=1:boxcolor=black@0.6[r];[l][r]hstack=shortest=1[v]" \
    -map "[v]" -map 1:a? -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -c:a copy -f mp4 $o.tmp && mv $o.tmp $o && echo "pairs1108: $o"
done
