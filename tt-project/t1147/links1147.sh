#!/bin/bash
# t1147: second part of the 12:37 PST disk read. Read-only: deletes nothing, edits nothing.
# Run through fasth3-cpu. One folder a call, each under `timeout 120`.
#   links.raw   per first-level data folder its files with more than one hard link: folder, inode, 512-byte blocks
#               (the per-folder du counts such a file once in every folder that links it; the check's du counts it once)
#   leaves.tsv  the device weight cache leaves: bytes, change time (PST), path
#   root.tsv    the open tasks' folders under tt-project/: bytes, path
D=/home/smarton/fasth3/data
P=/home/smarton/fasth3/tt-metal/tt-project
T=$P/t1147/read-1202-1237
: > "$T/links.raw"; : > "$T/leaves.tsv"; : > "$T/root.tsv"; : > "$T/links.err"
start=$(date +%s)
for f in $(ls "$D"); do
  timeout 120 find "$D/$f" -xdev -type f -links +1 -printf "$f\t%i\t%b\n" >> "$T/links.raw" 2>/dev/null
  [ $? = 124 ] && echo "$f find-timeout" >> "$T/links.err"
done
for c in "$D"/t*/dit_cache*/minimax-h3 "$D"/t*/*/dit_cache*/minimax-h3; do
  [ -d "$c" ] || continue
  for l in "$c"/*; do
    [ -d "$l" ] || continue
    b=$(timeout 120 du -sx -B1 "$l" 2>/dev/null | cut -f1); [ -n "$b" ] || b=unknown
    printf '%s\t%s\t%s\n' "$b" "$(TZ=America/Los_Angeles stat -c %z "$l" | cut -c1-16)" "$l" >> "$T/leaves.tsv"
  done
done
for t in t1123 t1140 t1143 t1150 t1151 t1160 t1161 t1162 t1165 t1166; do
  [ -d "$P/$t" ] || continue
  b=$(timeout 120 du -sx -B1 "$P/$t" 2>/dev/null | cut -f1); [ -n "$b" ] || b=unknown
  printf '%s\t%s\n' "$b" "$P/$t" >> "$T/root.tsv"
done
echo "links rc=0 secs=$(( $(date +%s) - start )) $(TZ=America/Los_Angeles date '+%F %T %Z') free=$(df -BG --output=avail /home | tail -1 | tr -dc 0-9)G" > "$T/links.done"
