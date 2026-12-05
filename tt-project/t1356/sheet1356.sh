#!/bin/bash
# t1356: a side-by-side sheet of the head, as served (2e, top) against first latent held (2h, bottom), raw exports.
# Usage: sheet1356.sh <seed>   (through tt-project/harness/bin/fasth3-cpu)
set -euo pipefail
X=/home/smarton/fasth3/private/head-dip-rate/input
S=${1:?seed}
O=$X/sheets; mkdir -p "$O"
SEL="eq(n\,0)+eq(n\,2)+eq(n\,4)+eq(n\,6)+eq(n\,8)+eq(n\,12)+eq(n\,16)+eq(n\,24)+eq(n\,120)"
for a in 2e 2h; do
  ffmpeg -nostdin -v error -y -threads 2 -i "$X/clips-2p/v1t-ex4s-10-f8-$a-s$S-raw.mp4" \
    -vf "select='$SEL',crop=448:416:128:224,tile=9x1" -frames:v 1 -vsync 0 "$O/head-$a-s$S.png"
done
ffmpeg -nostdin -v error -y -i "$O/head-2e-s$S.png" -i "$O/head-2h-s$S.png" -filter_complex vstack "$O/head-2e-over-2h-s$S.png"
echo "$O/head-2e-over-2h-s$S.png (frames 0 2 4 6 8 12 16 24 120; top as served, bottom first latent held)"
