#!/bin/bash
# Task 1612: seed-43 start-picture pairs on the tip (8-step as served left, the arm right, each colour video over its
# difference video) and a still sheet of Flash against Flash + low-res (seed 44). Run: fasth3-cpu bash pairs43-1612.sh
set -u
M=/home/smarton/fasth3/data/t1612/measure
P=/home/smarton/fasth3/private/sol-vs-flash/head-a29b7b89691c/pairs
C=$M/crf17
st() { echo "[$1:v]split[a$1][b$1];[a$1]format=yuv420p[c$1];[b$1]format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p[d$1];[c$1][d$1]vstack=inputs=2"; }
pair() { # left stem, right stem, out
  [ -s "$3" ] && { echo "HAVE $3"; return; }
  ffmpeg -v error -y -threads 4 -i $C/$1-crf17.mp4 -i $C/$2-crf17.mp4 -filter_complex "$(st 0)[l];$(st 1)[r];[l][r]hstack=inputs=2" \
    -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -threads 4 "$3.tmp.mp4" && mv "$3.tmp.mp4" "$3" && echo "PAIR $3"
}
pair t1612-hf-hex4s-n243-f8-a-s43 t1612-hf-hex4s-n243-f8-a-s43-l $P/hf8-served-left-hf8-lowres-right-pic-s43.mp4
pair t1612-hf-hex4s-n243-f8-a-s43 t1612-hf-hex4s-n243-f8-a-s43-a $P/hf8-served-left-hf8-sol-right-pic-s43.mp4
pair t1612-hf-hex4s-n243-f8-a-s43 t1612-flash-ex4s-n243-f6-a-s43 $P/hf8-served-left-flash-authorlen-right-pic-s43.mp4
SEL="select='eq(n\,0)+eq(n\,1)+eq(n\,2)+eq(n\,5)+eq(n\,8)+eq(n\,20)+eq(n\,54)+eq(n\,120)',scale=448:-2,tile=8x1"
i=0
for s in t1612-flash-ex4s-n243-f6-a-s44 t1612-flash-ex4s-n243-f6-a-s44-l; do
  ffmpeg -v error -y -i $C/$s-crf17.mp4 -vf "$SEL" -frames:v 1 $M/look/frow-$i.png; i=$((i+1))
done
ffmpeg -v error -y -i $M/look/frow-0.png -i $M/look/frow-1.png -filter_complex vstack=2 $M/look/sheet-flash-lowres-pic-s44.png && echo "SHEET $M/look/sheet-flash-lowres-pic-s44.png"
echo PAIRS43_DONE
