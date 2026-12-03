#!/bin/bash
# t1198: sizes of the weight-cache folders (dit_cache*, any depth up to 3) under the data folder, one task folder
# at a time. Read only. Usage: leaves1198.sh <out dir>
D=/home/smarton/fasth3/data
O=${1:?out dir}
: > "$O/leaves.raw"; : > "$O/leaves.err"; : > "$O/caches.txt"
for t in "$D"/*; do
  [ -d "$t" ] && [ ! -L "$t" ] || continue
  timeout 60 find "$t" -xdev -maxdepth 3 -type d -name 'dit_cache*' -prune -print >> "$O/caches.txt" 2>> "$O/leaves.err" || echo "FIND-TIMEOUT-OR-ERR $t" >> "$O/leaves.err"
done
while read -r c; do
  timeout 60 du -xBM -d 4 "$c" >> "$O/leaves.raw" 2>> "$O/leaves.err" || echo "TIMEOUT-OR-ERR $c" >> "$O/leaves.err"
done < "$O/caches.txt"
TZ=America/Los_Angeles date '+%m-%d %H:%M:%S %Z' > "$O/leaves.done"
