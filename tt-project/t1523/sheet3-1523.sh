#!/usr/bin/env bash
# Task 1523: head crops of frames 0 1 2 3 4 8 on the hedgehog start-picture clips, served two-pass (top row)
# against 2pLs3 (bottom row), per seed. Crop 320x300 at x 192, y 280 (the rule's head window 224x208 at
# x 240, y 328 with a margin), shown at 1.5x. One ffmpeg at a time through fasth3-cpu. Writes only $R/sheets.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; CPU=$T/harness/bin/fasth3-cpu
R=/home/smarton/fasth3/private/eros-adapters/round3
SRV2P=/home/smarton/fasth3/private/fast-vs-full/clips
SEL="select='eq(n\,0)+eq(n\,1)+eq(n\,2)+eq(n\,3)+eq(n\,4)+eq(n\,8)',crop=320:300:192:280,scale=480:450,tile=6x1"
mkdir -p "$R/sheets"
for s in 44 42 43; do
    o=$R/sheets/head-served2p-vs-2pLs3-s$s.jpg
    [ -s "$o" ] && continue
    "$CPU" ffmpeg -v error -y -threads 4 -i "$SRV2P/v1t-ex4s-10-f8-2p-s$s-raw.mp4" -i "$R/clips/2pLs3-ex4s-10-f4r3-2e-s$s-raw.mp4" -filter_complex \
        "[0:v]$SEL[a];[1:v]$SEL[b];[a][b]vstack=inputs=2[v]" -map "[v]" -frames:v 1 -q:v 3 "$o" </dev/null || echo "FAILED $o"
done
ls -la "$R/sheets" | grep head-
