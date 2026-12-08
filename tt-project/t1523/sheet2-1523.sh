#!/usr/bin/env bash
# Task 1523: closer look at the middle of the pan, S (top) against L (bottom), frames 45 60 75 90, per seed.
set -u
R=/home/smarton/fasth3/private/eros-adapters/round3
SRVPAN=/home/smarton/fasth3/private/fast-vs-full/headturn/pan/clips
for s in 44 42 43; do
    o=$R/sheets/pan-mid-S-vs-L-s$s.jpg; [ -s "$o" ] && continue
    ffmpeg -v error -y -threads 4 -i "$SRVPAN/srv-ex2fl-10-f4-eu-s$s-raw.mp4" -i "$R/clips/L-ex2fl-10-f4-eu-s$s-raw.mp4" -filter_complex \
      "[0:v]select='eq(n\,45)+eq(n\,60)+eq(n\,75)+eq(n\,90)',scale=480:274,tile=4x1[a];[1:v]select='eq(n\,45)+eq(n\,60)+eq(n\,75)+eq(n\,90)',scale=480:274,tile=4x1[b];[a][b]vstack=inputs=2[v]" \
      -map "[v]" -frames:v 1 -q:v 3 "$o" </dev/null
done
