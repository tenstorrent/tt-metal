#!/bin/bash
# Task 1508: rabbit-ear sheets for the by-eye read (R7, ghost ears). One sheet per seed and frame (60, 120, 180):
# top row S, L, ML, L4s; bottom row L3, ML3, 2pL3, 2pLs3. Each cell: the 480x320 window at x=700, y=0 of the 1344x768 frame.
# Run: tt-project/harness/bin/fasth3-cpu tt-project/t1508/ears1508.sh
set -u
R1=/home/smarton/fasth3/private/eros-adapters; R=$R1/round2; R22=/home/smarton/fasth3/private/fast-vs-full
O=$R/look/ears; mkdir -p "$O"; rc=0
for s in 44 42 43; do
  L4=$R/clips/L4s-ex4fl-10-f4-eu-s$s-raw.mp4; [ -s "$L4" ] || L4=$R1/clips/Ls-ex4fl-10-f4-eu-s$s-raw.mp4
  for f in 60 120 180; do
    o=$O/ears-s$s-f$f.jpg; [ -s "$o" ] && continue
    c="select='eq(n\,$f)',crop=480:320:700:0"
    ffmpeg -v error -y -i "$R22/clips/srv-ex4fl-10-f4-eu-s$s-raw.mp4" -i "$R1/clips/L-ex4fl-10-f4-eu-s$s-raw.mp4" \
      -i "$R/clips/ML-ex4fl-10-f4-eu-s$s-raw.mp4" -i "$L4" -i "$R1/clips/L3-ex4fl-10-f3-eu-s$s-raw.mp4" \
      -i "$R/clips/ML3-ex4fl-10-f3-eu-s$s-raw.mp4" -i "$R/clips/2pL3-ex4fl-10-f4r3-2e-s$s-raw.mp4" \
      -i "$R/clips/2pLs3-ex4fl-10-f4r3-2e-s$s-raw.mp4" \
      -filter_complex "[0]$c[a];[1]$c[b];[2]$c[c];[3]$c[d];[4]$c[e];[5]$c[f];[6]$c[g];[7]$c[h];[a][b][c][d]hstack=4[t];[e][f][g][h]hstack=4[u];[t][u]vstack" \
      -frames:v 1 -q:v 2 "$o.tmp.jpg" </dev/null && mv "$o.tmp.jpg" "$o" || { echo "FAILED s$s f$f"; rc=1; }
  done
done
ls "$O" | wc -l; exit $rc
