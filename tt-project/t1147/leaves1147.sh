#!/bin/bash
# t1147: sizes of the weight-cache folders (dit_cache*) under the data folder, one task folder at a time.
# Read only. Usage: leaves1147.sh <out dir>
D=/home/smarton/fasth3/data
O=${1:?out dir}
: > "$O/leaves.raw"; : > "$O/leaves.err"
for c in "$D"/t*/dit_cache*; do
  [ -d "$c" ] && [ ! -L "$c" ] || continue
  timeout 60 du -xBM -d 4 "$c" >> "$O/leaves.raw" 2>> "$O/leaves.err" || echo "TIMEOUT-OR-ERR $c" >> "$O/leaves.err"
done
date '+%m-%d %H:%M:%S %Z' > "$O/leaves.done"
