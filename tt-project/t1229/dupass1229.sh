#!/bin/bash
# Read only: real size (du -sxm under timeout 120) of each entry of the data folder and of
# tt-project/worktrees. Usage: dupass1229.sh <out dir>. Writes du-data.tsv, du-wt.tsv, dupass.done.
set -u
OUT=$1
D=/home/smarton/fasth3/data
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees
: > "$OUT/du-data.tsv"; : > "$OUT/du-wt.tsv"
echo "start $(TZ=America/Los_Angeles date '+%F %T PST')" > "$OUT/dupass.log"
for p in "$D"/* "$D"/.[!.]*; do
  [ -e "$p" ] || continue
  s=$(timeout 120 du -sxm "$p" 2>/dev/null | cut -f1); rc=$?
  printf '%s\t%s\t%s\n' "${s:-TIMEOUT}" "$p" "$(TZ=America/Los_Angeles date '+%T')" >> "$OUT/du-data.tsv"
done
echo "data done $(TZ=America/Los_Angeles date '+%F %T PST')" >> "$OUT/dupass.log"
for p in "$W"/* "$W"/.[!.]*; do
  [ -e "$p" ] || continue
  s=$(timeout 120 du -sxm "$p" 2>/dev/null | cut -f1)
  printf '%s\t%s\t%s\n' "${s:-TIMEOUT}" "$p" "$(TZ=America/Los_Angeles date '+%T')" >> "$OUT/du-wt.tsv"
done
echo "wt done $(TZ=America/Los_Angeles date '+%F %T PST')" >> "$OUT/dupass.log"
df -BM /home | tail -1 >> "$OUT/dupass.log"
touch "$OUT/dupass.done"
