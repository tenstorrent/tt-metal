#!/bin/bash
# rampsheet1220.sh: one still to judge the re-encoded ramp clips by the look (task #1220, CPU only, read only on the chat's files).
# Middle 448x384 of the 1344x768 frame at 1:1, left to right: as served clip 1's last frame (the model's own level),
# ramp clip 1's last frame, ramp clip 8's last frame; second row: level 0.85 clip 8's last frame, ramp clip 8's
# middle frame (frame 120), as served clip 8's last frame.
# usage (project root): ttp detach rampsheet1220 -- tt-project/harness/bin/fasth3-cpu bash tt-project/t1220/rampsheet1220.sh
set -u
U=/home/smarton/chat-run/fl/chain8-lx
P=/home/smarton/fasth3/private/lx-chain-runaway
T=$P/sheets/tmp1220
mkdir -p "$T"
ffmpeg -v error -y -threads 4 -i "$P/chain8-lxlev1r/c8.mp4" -vf "select='eq(n,120)'" -frames:v 1 "$T/r8mid.png" || exit 1
C="crop=448:384:448:192"
ffmpeg -v error -y -threads 4 -i "$U/last1.png" -i "$P/chain8-lxlev1r/last1.png" -i "$P/chain8-lxlev1r/last8.png" \
  -i "$P/chain8-lxlev085/last8.png" -i "$T/r8mid.png" -i "$U/last8.png" \
  -filter_complex "[0:v]$C[a];[1:v]$C[b];[2:v]$C[c];[3:v]$C[d];[4:v]$C[e];[5:v]$C[f];[a][b][c]hstack=3[t];[d][e][f]hstack=3[u];[t][u]vstack[v]" \
  -map "[v]" -frames:v 1 -q:v 2 "$P/sheets/ramp-reencoded-crops.jpg" || exit 1
echo "ramp sheet done $(TZ=America/Los_Angeles date '+%H:%M:%S %Z'): $P/sheets/ramp-reencoded-crops.jpg"
