#!/bin/bash
# t1356: whole-frame sheet of the one-pass 896x512 clips late in the clip, switch N (sn, top) against first latent
# held (sh, bottom), with the mean luma of each frame. Usage: sheet_late.sh <seed>  (through harness/bin/fasth3-cpu)
set -euo pipefail
X=/home/smarton/fasth3/private/head-dip-rate/input
S=${1:?seed}
O=$X/sheets; mkdir -p "$O"
SEL="eq(n\,8)+eq(n\,60)+eq(n\,120)+eq(n\,180)+eq(n\,239)"
for a in sn sh; do
  ffmpeg -nostdin -v error -y -threads 2 -i "$X/clips/v1t-ex4s-10-f8-$a-s$S.mp4" \
    -vf "select='$SEL',scale=448:256,tile=5x1" -frames:v 1 -vsync 0 "$O/late-$a-s$S.png"
  echo -n "$a s$S mean luma at frames 8 60 120 180 239:"
  ffmpeg -nostdin -v error -threads 2 -i "$X/clips/v1t-ex4s-10-f8-$a-s$S.mp4" \
    -vf "select='$SEL',signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=-" -vsync 0 -f null - | grep YAVG | cut -d= -f2 | tr '\n' ' '
  echo
done
ffmpeg -nostdin -v error -y -i "$O/late-sn-s$S.png" -i "$O/late-sh-s$S.png" -filter_complex vstack "$O/late-sn-over-sh-s$S.png"
echo "$O/late-sn-over-sh-s$S.png (frames 8 60 120 180 239; top switch N = as served's small pass, bottom first latent held)"
