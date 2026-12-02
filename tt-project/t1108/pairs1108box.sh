#!/bin/bash
# t1108: like pairs1108.sh, with the SAME-DRIVER ltx-rt clip on the left: task #1109's renders of the same request on
# ltx-rt 2c54fa19e0ee through our own driver on blx04 (label s000 = the Turbo file as it is, s025 = Mystic 0.25; all
# dense, same start noise, 243 frames, same export recipe), copied read-only into clips/ltxrt-box-<arm>-ex4-s<seed>.mp4.
# Left ltx-rt, right tt-metal main, 1280 px wide, main's sound. A rerun skips what is there. Through fasth3-cpu.
#   pairs1108box.sh <m025|v1t>
P=/home/smarton/fasth3/tt-metal/tt-project; CPU=$P/harness/bin/fasth3-cpu
F=/home/smarton/fasth3/private/fine-noise/main-vs-ltx-rt; S=/home/smarton/fasth3/private/fine-noise/repaint-ltx-rt/clips
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
L=${1:?label}
# hf, lx: task #1109's adapter rows (HyperFlow: the tree's default ran all dense; LightX2V: its dense-by-request clip, and where
# that seed has none, its default dsss clip, named in the label and the file name).
case $L in m025) SRC=s025-f8-d; NAME="Mystic 0.25, 8 forwards" ;; v1t) SRC=s000-f8-d; NAME="10Eros-Max Turbo, 8 forwards" ;;
  hf) SRC=hf-f8-t; NAME="HyperFlow, 8 dense forwards" ;; lx) SRC=lx-f4-d; NAME="LightX2V, 4 forwards" ;;
  *) echo "pairs1108box: no ltx-rt clip for $L"; exit 0 ;; esac
mkdir -p $F/pairs || exit 3
for s in 42 43 44; do
  a=$S/$SRC-s$s.mp4; b=$F/clips/main-$L-ex4-s$s.mp4; c=$F/clips/ltxrt-box-$L-ex4-s$s.mp4; o=$F/pairs/ex4-s$s-$L-ltxrt-samedriver_left-main_right.mp4; T=
  if [ $L = lx ] && [ ! -e $a ]; then a=$S/lx-f4-t-s$s.mp4; c=$F/clips/ltxrt-box-lx-dsss-ex4-s$s.mp4; o=$F/pairs/ex4-s$s-lx-ltxrt-samedriver-dsss_left-main-dense_right.mp4; T=" (Sol dsss)"; fi
  [ -e $a ] && [ -e $b ] || { echo "pairs1108box: $L seed $s: a clip is missing"; continue; }
  [ -e $c ] || { cp $a $c.tmp && mv $c.tmp $c; }
  [ -e $o ] && continue
  $CPU /usr/bin/ffmpeg -hide_banner -loglevel error -y -i $c -i $b -filter_complex \
    "[0:v]scale=640:-2,drawtext=fontfile=$FONT:text='ltx-rt 2c54fa19 same driver, $NAME$T, seed $s':x=8:y=8:fontsize=16:fontcolor=white:box=1:boxcolor=black@0.6[l];[1:v]scale=640:-2,drawtext=fontfile=$FONT:text='tt-metal main, $NAME, seed $s':x=8:y=8:fontsize=16:fontcolor=white:box=1:boxcolor=black@0.6[r];[l][r]hstack=shortest=1[v]" \
    -map "[v]" -map 1:a? -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -c:a copy -f mp4 $o.tmp && mv $o.tmp $o && echo "pairs1108box: $o"
done
