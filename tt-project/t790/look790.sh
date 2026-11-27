#!/bin/bash
# t790: montages for the 5-seed look (CPU only; run through harness/bin/fasth3-cpu). Out: data/t790/sheets/look_*.jpg
set -o pipefail
R=/home/smarton/fasth3/data/t790; Q=$R/sheets; T=$R/tmp/look; mkdir -p $T
ff() { nice -n 19 ffmpeg -v error -y "$@" < /dev/null; }
stack() { # stack <out> <in>...: the inputs one under another
  local o=$1; shift; local a=() n=$#; for f in "$@"; do a+=(-i $f); done
  ff "${a[@]}" -filter_complex "vstack=inputs=$n" -frames:v 1 -q:v 3 $o
}
for fr in 158 243; do
  [ -s $Q/f${fr}_s4.jpg ] || continue
  stack $Q/look_strips_f$fr.jpg $Q/f${fr}_s{0,1,2,3,4}.jpg      # per seed: 8 frames FastH3 over 8 frames 10Eros-Max
  stack $Q/look_mid_f$fr.jpg $Q/mid_f${fr}_s{0,1,2,3,4}.jpg     # per seed: middle frame FastH3 | 10Eros-Max
done
for fr in 158 243; do
  [ -s $R/out/fasth3sol_f$fr/seed4.mp4 ] || continue
  m=$((fr / 2))
  for s in 0 1 2 3 4; do
    a=$R/out/fasth3_f$fr/seed$s.mp4; c=$R/out/fasth3sol_f$fr/seed$s.mp4
    # middle frame: dense | Sol | 4x their difference
    ff -i $a -i $c -filter_complex "[0:v]select='eq(n\,$m)',split[a][a2];[1:v]select='eq(n\,$m)',split[b][b2];[a2][b2]blend=all_mode=difference,lutyuv=y='clip(val*4,0,255)':u=128:v=128[d];[a][b][d]hstack=inputs=3" -frames:v 1 -q:v 3 $T/solmid_$s.jpg
    # the same frame's centre 448x384 at full size: dense | Sol | 4x difference (tile seams show here)
    ff -i $T/solmid_$s.jpg -filter_complex "[0:v]split=3[x][y][z];[x]crop=448:384:448:192[a];[y]crop=448:384:1792:192[b];[z]crop=448:384:3136:192[d];[a][b][d]hstack=inputs=3" -frames:v 1 -q:v 2 $T/solcrop_$s.jpg
  done
  stack $Q/look_solmid_f$fr.jpg $T/solmid_{0,1,2,3,4}.jpg
  stack $Q/look_solcrop_f$fr.jpg $T/solcrop_{0,1,2,3,4}.jpg
  stack $Q/look_solstrips_f$fr.jpg $Q/sol_f${fr}_s{0,1,2,3,4}.jpg  # per seed: 8 frames dense over 8 frames Sol
done
ls -la $Q/look_*.jpg
