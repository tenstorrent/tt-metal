#!/bin/bash
# Background-stability rows of task 932: cache off (dense) against threshold 0.06276, same seeds, per cell.
# Usage: bg932.sh   (CPU only, through fasth3-cpu; rows: data/t932/out/bg/rows.jsonl)
set -eo pipefail
R=/home/smarton/fasth3/tt-metal
D=/home/smarton/fasth3/data/t932/out
V=/home/smarton/fasth3/private/t932-stepcache-nt/bg
mkdir -p "$D/bg" "$V"
for cell in 6s-text:f158:t2v 6s-image:f158:fl2v 10s-text:f243:t2v 10s-image:f243:fl2v; do
  IFS=: read -r name dir kind <<<"$cell"
  out="$D/bg/nt-$name.jsonl"
  [ -s "$out.done" ] && continue
  rm -f "$out"
  "$R/tt-project/harness/bin/fasth3-cpu" "$R/python_env/bin/python" "$R/tt-project/t990/bgstab.py" \
    "$D/$dir" "$D/$dir" --out "$out" --viz "$V" \
    --dense-glob "${kind}_*_off.mp4" --arm-glob "${kind}_*_0.06276.mp4" --cell "nt-$name"
  date > "$out.done"
done
cat "$D"/bg/nt-*.jsonl > "$D/bg/rows.jsonl"
