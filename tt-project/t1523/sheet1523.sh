#!/usr/bin/env bash
# Task 1523: frame sheets of the pan pairs, S (top row) against L (bottom row), frames 0 30 60 ... 240.
set -u
R=/home/smarton/fasth3/private/eros-adapters/round3
SRVPAN=/home/smarton/fasth3/private/fast-vs-full/headturn/pan/clips
mkdir -p "$R/sheets"
for s in 44 42 43; do
    o=$R/sheets/pan-S-vs-L-s$s.jpg; [ -s "$o" ] && continue
    ffmpeg -v error -y -threads 4 -i "$SRVPAN/srv-ex2fl-10-f4-eu-s$s-raw.mp4" -i "$R/clips/L-ex2fl-10-f4-eu-s$s-raw.mp4" -filter_complex \
      "[0:v]select='not(mod(n\,30))',scale=320:183,tile=9x1[a];[1:v]select='not(mod(n\,30))',scale=320:183,tile=9x1[b];[a][b]vstack=inputs=2[v]" \
      -map "[v]" -frames:v 1 -q:v 3 "$o" </dev/null
done
