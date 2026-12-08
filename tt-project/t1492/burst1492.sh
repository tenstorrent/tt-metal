#!/bin/bash
# Task 1492: burst strips for the look (CPU, ffmpeg; run through fasth3-cpu). Per seed and arm, the band y=130..430 of
# five consecutive frames (58-62, 118-122, 178-182) stacked top to bottom at native size, from the labelled pair clip.
set -u
L=/home/smarton/fasth3/data/t1492/post/flashp1-vs-flashd1/look
O=/home/smarton/fasth3/data/t1492/post/flashp1-vs-flashd1/lookpng
for s in 45 46 47; do
    k=cams-n243-f6-t-s$s; d=$O/s$s
    for c in 60 120 180; do
        for a in dense:0 sparse:1344; do
            ffmpeg -v error -y -threads 4 -i "$L/$k-dense-sparse.mp4" \
                -vf "select='between(n\,$((c-2))\,$((c+2)))',crop=1344:300:${a#*:}:130,tile=1x5" -frames:v 1 "$d/burst-${a%%:*}-f$((c-2))-$((c+2)).png" || exit 1
        done
    done
    echo "s$s: $(ls "$d" | wc -l) files"
done
echo burst1492 done
