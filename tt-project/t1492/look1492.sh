#!/bin/bash
# Task 1492: still pictures of the look files, for a viewer that reads PNG only (CPU, ffmpeg; run through fasth3-cpu).
# Per seed: page frames (pair over its difference videos) at 8,24,60,120,180,235 scaled to 1568 wide; the native
# difference frame of each arm at 59,119,179; each 2x crop sheet cut into three pieces of two frames (rows dense / sparse).
set -u
L=/home/smarton/fasth3/data/t1492/post/flashp1-vs-flashd1/look
O=/home/smarton/fasth3/data/t1492/post/flashp1-vs-flashd1/lookpng
for s in 45 46 47; do
    k=cams-n243-f6-t-s$s; d=$O/s$s; mkdir -p "$d"
    ffmpeg -v error -y -threads 4 -i "$L/$k-page.mp4" \
        -vf "select='eq(n\,8)+eq(n\,24)+eq(n\,60)+eq(n\,120)+eq(n\,180)+eq(n\,235)',scale=1568:-2" -vsync 0 "$d/page-%d.png" || exit 1
    i=1; for f in 8 24 60 120 180 235; do mv "$d/page-$i.png" "$d/page-f$f.png"; i=$((i+1)); done
    for a in flashd1:dense flashp1:sparse; do
        ffmpeg -v error -y -threads 4 -i "$L/${a%%:*}-$k-diff.mp4" -vf "select='eq(n\,59)+eq(n\,119)+eq(n\,179)'" -vsync 0 "$d/diff-${a#*:}-%d.png" || exit 1
        i=1; for f in 60 120 180; do mv "$d/diff-${a#*:}-$i.png" "$d/diff-${a#*:}-f$f.png"; i=$((i+1)); done
    done
    for w in centre left right ground; do
        j=0; for t in f8-f24 f60-f120 f180-f235; do
            ffmpeg -v error -y -i "$L/$k-$w.png" -vf "crop=iw/3:ih:$j*iw/3:0" "$d/crop-$w-$t.png" || exit 1
            j=$((j+1))
        done
    done
    echo "s$s: $(ls "$d" | wc -l) files"
done
echo look1492 done
