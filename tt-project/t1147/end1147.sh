#!/bin/bash
# t1147: closing read of the data folder, one top-level entry a call (never the whole folder in one du). Read only.
# Appends "<entry>\t<G or timeout>" to <out dir>/du.tsv and skips entries already there, so a rerun resumes.
# Usage: end1147.sh <out dir>
D=/home/smarton/fasth3/data
O=${1:?out dir}
touch "$O/du.tsv"
[ -s "$O/start" ] || echo "$(TZ=America/Los_Angeles date '+%T %Z') free=$(df -BG --output=avail /home | tail -1 | tr -dc 0-9)G" > "$O/start"
for p in "$D"/* "$D"/.[!.]*; do
  [ -e "$p" ] && [ ! -L "$p" ] || continue
  n=${p##*/}
  grep -q "^$n	" "$O/du.tsv" && continue
  s=$(timeout 60 du -sxBM "$p" 2>/dev/null | cut -f1); [ -n "$s" ] || s=timeout
  printf '%s\t%s\n' "$n" "$s" >> "$O/du.tsv"
done
echo "$(TZ=America/Los_Angeles date '+%T %Z') free=$(df -BG --output=avail /home | tail -1 | tr -dc 0-9)G" > "$O/done"
