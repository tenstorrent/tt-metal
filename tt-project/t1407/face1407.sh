#!/bin/bash
# Task 1407: the alley face sheets of rule line (b): 2x crops at frames 120 150 152 154 180, one row a clip,
# each clip with its own window around the head (face-windows.txt). CPU only.
#   face1407.sh [SIZE] [ZOOM] [SUFFIX]     default 96 2 "" -> crops/face-alley-s<seed>.png
set -u
T=$(cd "$(dirname "$0")" && pwd)
O=/home/smarton/fasth3/data/t1407/out/mys
C=/home/smarton/fasth3/private/mystic-twopass/crops
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
S=${1:-96}; Z=${2:-2}; SUF=${3:-}
mkdir -p "$C"
for seed in 6 7 8; do
  items=()
  while read -r sd label token x1 y1 x2 y2 x3 y3; do
    [ "$sd" = "$seed" ] || continue
    h=$((S / 2)); wins=""
    for f in 120 150 152 154 180; do
      if [ "$f" -le 150 ]; then x=$(( x1 + (x2 - x1) * (f - 120) / 30 )); y=$(( y1 + (y2 - y1) * (f - 120) / 30 ))
      else x=$(( x2 + (x3 - x2) * (f - 150) / 30 )); y=$(( y2 + (y3 - y2) * (f - 150) / 30 )); fi
      wins="$wins${wins:+;}$((x - h)),$((y - h)),$S,$S"
    done
    items+=("$label-s$seed=$O/mys-$token.yuv@$wins")
  done < <(grep -v '^#' "$T/face-windows.txt")
  ZOOM=$Z "$CPU" "$PY" -I -B "$T/face1407.py" faces "$C/face-alley-s$seed$SUF.png" 120,150,152,154,180 "${items[@]}" 2>&1 | tail -1
done
