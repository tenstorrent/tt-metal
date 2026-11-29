#!/bin/bash
# t1007: the side-by-side look of a 15 s cell, dense above Sol, per seed: three frames of the whole picture (2 s, 7 s,
# 14 s) and the static-background crop of bgstab.py at full size (frames 300 and 312, half a second apart).
#   fasth3-cpu bash sbs1007.sh <label> <cell>      writes /home/smarton/fasth3/private/sol-mystic-15s-sheet/sbs/<label>.s<seed>.{frames,crop}.jpg
set -eo pipefail
L=${1:?label}; C=${2:?cell}; R=/home/smarton/fasth3/data/t1007; S=/home/smarton/fasth3/private/sol-mystic-15s-sheet/sbs
D=$R/out025-bc83f80b9d3c/$C; mkdir -p $S
for s in 0 1 2; do
  [ -e $D/dense_s$s.mp4 ] && [ -e $D/sol_s$s.mp4 ] || continue
  w=448; [[ $C != *-portrait ]] || w=384
  sel="select='eq(n\,48)+eq(n\,168)+eq(n\,336)',scale=$w:-2,tile=3x1"
  ffmpeg -nostdin -loglevel error -y -threads 4 -i $D/dense_s$s.mp4 -i $D/sol_s$s.mp4 \
    -filter_complex "[0:v]$sel[a];[1:v]$sel[b];[a][b]vstack" -frames:v 1 -q:v 3 $S/$L.s$s.frames.jpg
  crop=$(python3 -c "
import json,sys
for l in open('$R/post/$L.bg.jsonl'):
    r=json.loads(l)
    if r['label']=='s$s' and r.get('crop'): x,y,w,h=r['crop']; print(f'crop={w}:{h}:{x}:{y}')
")
  [ -n "$crop" ] || continue
  sel="select='eq(n\,300)+eq(n\,312)',$crop,scale=iw*1.5:-2:flags=neighbor,tile=2x1"
  ffmpeg -nostdin -loglevel error -y -threads 4 -i $D/dense_s$s.mp4 -i $D/sol_s$s.mp4 \
    -filter_complex "[0:v]$sel[a];[1:v]$sel[b];[a][b]vstack" -frames:v 1 -q:v 2 $S/$L.s$s.crop.jpg
done
ls $S | grep "^$L\." | tr '\n' ' '
