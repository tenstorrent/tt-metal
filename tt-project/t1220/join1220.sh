#!/bin/bash
# join1220.sh: the join shown at one join, at 1:1 (task #1220, coordinator order of 03:21 PST 12-03). CPU only: it re-encodes
# frames of clips that exist. Left = as served (the chat's chain, read only), right = level 0.85: the last second of clip K
# and the first second of clip K+1, the middle 672x384 of the 1344x768 frame without resizing, so a softer first frame shows.
# Also a still of the two frames at the join (frame 23 above frame 24 of the strip).
# usage (project root): ttp detach join1220 -- tt-project/harness/bin/fasth3-cpu bash tt-project/t1220/join1220.sh [K]
set -u
K=${1:-7}; N=$((K + 1))
U=/home/smarton/chat-run/fl/chain8-lx
P=/home/smarton/fasth3/private/lx-chain-runaway
C="crop=672:384:336:192"
O="$P/pairs/join$K$N-crop-as-served_vs_level085.mp4"
ffmpeg -v error -y -threads 4 -sseof -1 -i "$U/c$K.mp4" -t 1 -i "$U/c$N.mp4" -sseof -1 -i "$P/chain8-lxlev085/c$K.mp4" -t 1 -i "$P/chain8-lxlev085/c$N.mp4" \
  -filter_complex "[0:v][1:v]concat=n=2:v=1,$C[a];[2:v][3:v]concat=n=2:v=1,$C[b];[a][b]hstack[v]" -map "[v]" -an -c:v libx264 -crf 12 -pix_fmt yuv420p "$P/pairs/.join.new.mp4" \
  && mv "$P/pairs/.join.new.mp4" "$O" || exit 1
# The still: clip K's last frame above clip N's first frame, each decoded from its own mp4 (not picked by index from the strip:
# the strip's cut is at frame 24 or 25, as the two one-second cuts need not be 24 frames each).
T="$P/sheets/tmp1220"; mkdir -p "$T"
for a in "s $U" "l $P/chain8-lxlev085"; do
  set -- $a
  ffmpeg -v error -y -threads 4 -sseof -0.5 -i "$2/c$K.mp4" -update 1 "$T/j-$1-last.png" || exit 1
  ffmpeg -v error -y -threads 4 -i "$2/c$N.mp4" -frames:v 1 "$T/j-$1-first.png" || exit 1
done
ffmpeg -v error -y -threads 4 -i "$T/j-s-last.png" -i "$T/j-l-last.png" -i "$T/j-s-first.png" -i "$T/j-l-first.png" \
  -filter_complex "[0:v]$C[a];[1:v]$C[b];[2:v]$C[c];[3:v]$C[d];[a][b]hstack[t];[c][d]hstack[u];[t][u]vstack[v]" \
  -map "[v]" -frames:v 1 -q:v 2 "$P/sheets/join$K$N-crop.jpg" || exit 1
ffprobe -v error -select_streams v:0 -show_entries stream=width,height,nb_frames,duration -of csv=p=0 "$O"
echo "join strip done $(TZ=America/Los_Angeles date '+%H:%M:%S %Z'): $O"
