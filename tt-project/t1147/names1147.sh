#!/bin/bash
# t1147: who among the non-terminal tasks names the weight caches of t772 and t807 (read only).
# Usage: names1147.sh <out dir with open-ids.txt>
D=/home/smarton/fasth3/data
P=/home/smarton/fasth3/tt-metal/tt-project
O=${1:?out dir}
: > "$O/links-open.raw"; : > "$O/grep-open.raw"; : > "$O/names.err"
while read -r id st; do
  t=t$id
  if [ -d "$D/$t" ]; then
    timeout 60 find "$D/$t" -maxdepth 6 -type l -printf '%p\t%l\n' 2>/dev/null | while IFS=$'\t' read -r p l; do
      r=$(readlink -m "$p")
      case "$r" in "$D"/t772/*|"$D"/t807/*|"$D"/t940/*|"$D"/t828/*) printf '%s\t%s\t%s\t%s\n' "$id" "$st" "$p" "$r";; esac
    done >> "$O/links-open.raw"
    [ "${PIPESTATUS[0]}" = 124 ] && echo "$t find-timeout" >> "$O/names.err"
  fi
  if [ -d "$P/$t" ]; then
    timeout 60 grep -rIlE 't772|t807|t940/dit_cache|comfy_pruned_v1t_|comfy_pruned_v1nm_' "$P/$t" --exclude-dir=.git --exclude='*.log' --exclude='*.raw' 2>/dev/null | sed "s/^/$id\t$st\t/" >> "$O/grep-open.raw"
  fi
done < "$O/open-ids.txt"
date '+%m-%d %H:%M:%S %Z' > "$O/names.done"
