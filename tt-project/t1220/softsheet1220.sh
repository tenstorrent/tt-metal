#!/bin/bash
# softsheet1220.sh: the softest frames of task #1205's blx04 arm mlev085 beside as served clip 1, for the
# "no single clip visibly soft" look (task #1220, CPU only, read only). 1:1 crops, 672x480 at (150,150).
# sheets/t1205-soft-crops.jpg: as served clip 1 frame 120 | mlev085 clip 3 frame 120 (lowest mid-clip D);
#   second row: mlev085 clip 3 frame 12 | mlev085 clip 8 frame 12 (the bottom of the glide after a join).
# usage (project root): ttp detach softsheet1220 -- tt-project/harness/bin/fasth3-cpu bash tt-project/t1220/softsheet1220.sh
set -u
P=/home/smarton/fasth3/private/lx-chain-runaway
T=$P/sheets/tmp1220
mkdir -p "$T"
g() { ffmpeg -v error -y -threads 4 -i "$1" -vf "select=eq(n\,$2),crop=672:480:150:150" -frames:v 1 "$T/soft-$3.png" || exit 1; }
g "$P/t1205/a/c1.mp4" 120 1
g "$P/t1205/mlev085/c3.mp4" 120 2
g "$P/t1205/mlev085/c3.mp4" 12 3
g "$P/t1205/mlev085/c8.mp4" 12 4
ffmpeg -v error -y -threads 4 -i "$T/soft-1.png" -i "$T/soft-2.png" -i "$T/soft-3.png" -i "$T/soft-4.png" \
  -filter_complex "[0:v][1:v]hstack[t];[2:v][3:v]hstack[u];[t][u]vstack[v]" -map "[v]" -frames:v 1 -q:v 2 "$P/sheets/t1205-soft-crops.jpg" || exit 1
echo "soft sheet done $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')"
