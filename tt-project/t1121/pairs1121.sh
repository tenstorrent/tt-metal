#!/bin/bash
# t1121: the four side-by-side pairs the counted text-only rows (set B of SHIMMER.txt) had none of. Same recipe as
# t1108/pairs1108box.sh: ltx-rt left, tt-metal main right, labelled, 1280 px wide, main's sound. Left: ltx-rt
# 8f79ff9811f4's all-dense exact-math clip; right: main a98a1131f38f (task 1060's renders, task 1119's crf 17 exports).
# A rerun skips what is there. Through fasth3-cpu. Pairs are half size for a look: never measure shimmer on them.
P=/home/smarton/fasth3/tt-metal/tt-project; CPU=$P/harness/bin/fasth3-cpu
F=/home/smarton/fasth3/private/fine-noise/main-vs-ltx-rt
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
for L in hf lx; do
  case $L in hf) NAME="HyperFlow, 8 dense forwards" ;; lx) NAME="LightX2V, 4 dense forwards" ;; esac
  for s in 42 43; do
    a=$F/clips/ltxrt-exact-$L-c4-s$s.mp4; b=$F/clips/main-$L-c4-s$s.mp4; o=$F/pairs/c4-s$s-$L-ltxrt-exact_left-main_right.mp4
    [ -e $a ] && [ -e $b ] || { echo "pairs1121: $L seed $s: a clip is missing"; continue; }
    [ -e $o ] && continue
    $CPU /usr/bin/ffmpeg -hide_banner -loglevel error -y -i $a -i $b -filter_complex \
      "[0:v]scale=640:-2,drawtext=fontfile=$FONT:text='ltx-rt 8f79ff98 exact math, $NAME, text only, seed $s':x=8:y=8:fontsize=16:fontcolor=white:box=1:boxcolor=black@0.6[l];[1:v]scale=640:-2,drawtext=fontfile=$FONT:text='tt-metal main a98a1131, $NAME, text only, seed $s':x=8:y=8:fontsize=16:fontcolor=white:box=1:boxcolor=black@0.6[r];[l][r]hstack=shortest=1[v]" \
      -map "[v]" -map 1:a? -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -c:a copy -f mp4 $o.tmp && mv $o.tmp $o && echo "pairs1121: $o"
  done
done
