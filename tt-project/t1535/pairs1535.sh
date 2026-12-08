#!/usr/bin/env bash
# Task 1535, step 1: slow-motion pairs of the first second of the hedgehog start-picture clips (request ex4s),
# served two-pass recipe left, 2pLs3 right, per seed: frames 0-24, each held for 8 frames (3 source frames a second),
# crop 480x360 at x 112, y 250 (the rule's head window with a margin) shown at 640x480, so 1280x480. The label carries
# the source frame number. One ffmpeg at a time through fasth3-cpu. Writes only $R/pairs/hedgehog-pop-slow-*.mp4 and
# $R/sheets/pop-frames012-*.jpg (frames 0 1 2 of both arms at full crop size).
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; CPU=$T/harness/bin/fasth3-cpu
R=/home/smarton/fasth3/private/eros-adapters/round3
SRV2P=/home/smarton/fasth3/private/fast-vs-full/clips
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
box="fontfile=$FONT:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=4:x=8:y=8"
cut="trim=end_frame=25,crop=480:360:112:250,scale=640:480:flags=bicubic,format=yuv420p"
for s in 44 42 43; do
    a=$SRV2P/v1t-ex4s-10-f8-2p-s$s-raw.mp4; b=$R/clips/2pLs3-ex4s-10-f4r3-2e-s$s-raw.mp4
    o=$R/pairs/hedgehog-pop-slow-served2p-vs-2pLs3-s$s.mp4
    [ -s "$o" ] || { "$CPU" ffmpeg -v error -y -threads 4 -i "$a" -i "$b" -filter_complex \
        "[0:v]$cut,drawtext=$box:text='served two-pass  seed $s  frame %{n}'[l];[1:v]$cut,drawtext=$box:text='2pLs3  seed $s  frame %{n}'[r];[l][r]hstack=inputs=2,setpts=8*PTS,fps=24[v]" \
        -map "[v]" -an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -r 24 -movflags +faststart "$R/tmp/$(basename "$o")" </dev/null \
        && mv "$R/tmp/$(basename "$o")" "$o" || echo "FAILED $o"; }
    j=$R/sheets/pop-frames012-served2p-vs-2pLs3-s$s.jpg
    sel="select='lt(n\,3)',crop=480:360:112:250,tile=3x1"
    [ -s "$j" ] || "$CPU" ffmpeg -v error -y -threads 4 -i "$a" -i "$b" -filter_complex \
        "[0:v]$sel[x];[1:v]$sel[y];[x][y]vstack=inputs=2[v]" -map "[v]" -frames:v 1 -q:v 3 "$j" </dev/null || echo "FAILED $j"
done
ls -la "$R/pairs" "$R/sheets" | grep "pop-"
