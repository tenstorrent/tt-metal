#!/bin/bash
# armsheet1220.sh: two stills to judge task #1205's blx04 arms mlev085 and m by the look (task #1220, CPU only, read only).
# Reads the last frames refold.sh exported (t1205/<arm>/last<k>.png, each clip's last frame as a client gets it).
# sheets/t1205-match-crops.jpg, middle 448x384 at 1:1: as served clip 1 | mlev085 clip 4 | mlev085 last clip;
#   second row: lev085 last clip | m last clip | as served last clip.
# sheets/t1205-match-whole.jpg, whole frames at 448x256: first picture | mlev085 clips 2, 5, last;
#   second row: as served clip 1 | as served last | lev085 last | m last.
# usage (project root): ttp detach armsheet1220 -- tt-project/harness/bin/fasth3-cpu bash tt-project/t1220/armsheet1220.sh
set -u
P=/home/smarton/fasth3/private/lx-chain-runaway
F=/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/first.jpg
last() { local n=8; while [ $n -gt 1 ] && [ ! -e "$P/t1205/$1/last$n.png" ]; do n=$((n - 1)); done; echo "$P/t1205/$1/last$n.png"; }
A=$(last a); L=$(last lev085); M=$(last mlev085); O=$(last m)
echo "last frames used: $A $L $M $O"
C="crop=448:384:448:192"
ffmpeg -v error -y -threads 4 -i "$P/t1205/a/last1.png" -i "$P/t1205/mlev085/last4.png" -i "$M" -i "$L" -i "$O" -i "$A" \
  -filter_complex "[0:v]$C[a];[1:v]$C[b];[2:v]$C[c];[3:v]$C[d];[4:v]$C[e];[5:v]$C[f];[a][b][c]hstack=3[t];[d][e][f]hstack=3[u];[t][u]vstack[v]" \
  -map "[v]" -frames:v 1 -q:v 2 "$P/sheets/t1205-match-crops.jpg" || exit 1
S="scale=448:256"
ffmpeg -v error -y -threads 4 -i "$F" -i "$P/t1205/mlev085/last2.png" -i "$P/t1205/mlev085/last5.png" -i "$M" \
  -i "$P/t1205/a/last1.png" -i "$A" -i "$L" -i "$O" \
  -filter_complex "[0:v]$S[a];[1:v]$S[b];[2:v]$S[c];[3:v]$S[d];[4:v]$S[e];[5:v]$S[f];[6:v]$S[g];[7:v]$S[h];[a][b][c][d]hstack=4[t];[e][f][g][h]hstack=4[u];[t][u]vstack[v]" \
  -map "[v]" -frames:v 1 -q:v 2 "$P/sheets/t1205-match-whole.jpg" || exit 1
echo "arm sheets done $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')"
