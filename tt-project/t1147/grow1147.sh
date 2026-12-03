#!/bin/bash
# t1147: size of the data folders of the open and just-finished tasks and what was written there in the last 90 min.
# Read only. Usage: grow1147.sh <out dir> <task folder>...
D=/home/smarton/fasth3/data
O=${1:?out dir}; shift
: > "$O/grow-du.tsv"; : > "$O/grow-new.tsv"
for t in "$@"; do
  [ -d "$D/$t" ] || { printf '%s\tabsent\n' "$t" >> "$O/grow-du.tsv"; continue; }
  s=$(timeout 60 du -sxBG "$D/$t" 2>/dev/null | cut -f1); [ -n "$s" ] || s=timeout
  printf '%s\t%s\n' "$t" "$s" >> "$O/grow-du.tsv"
  timeout 60 find "$D/$t" -maxdepth 6 -xdev -type f -mmin -90 -size +200M -printf "$t\t%s\t%TH:%TM\t%P\n" 2>/dev/null >> "$O/grow-new.tsv"
done
echo "$(TZ=America/Los_Angeles date '+%T %Z') free=$(df -BG --output=avail /home | tail -1 | tr -dc 0-9)G" > "$O/grow.done"
