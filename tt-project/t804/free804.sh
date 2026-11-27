#!/bin/bash
# t804: delete cache directories from the list in NOTES.md, one at a time, each only when
# no symlink in the data folder resolves into it and `lsof +D` shows no open file. rm runs at idle priority.
# Usage: free804.sh <log> <path under the data folder>...
set -u
D=/home/smarton/fasth3/data; LOG=$1; shift
say() { echo "$(TZ=America/Los_Angeles date '+%m-%d %H:%M:%S PST') $*" | tee -a "$LOG"; }
MAP=$(mktemp); trap 'rm -f "$MAP"' EXIT
find "$D" -xdev -path "$D/ltx25" -prune -o -type l -print 2>/dev/null | while read -r l; do readlink -f -- "$l"; done > "$MAP"
for t in "$@"; do
  p=$D/$t
  case $t in ""|/*|*..*|ltx25*|gemma*|t648/dit_cache/eros*|t648/dit_cache|t648|t707*|exabox*) say "REFUSED $t: not a delete target"; continue ;; esac
  [ -d "$p" ] && [ ! -L "$p" ] && [ "$(readlink -f -- "$p")" = "$p" ] || { say "SKIP $t: not a plain directory"; continue; }
  n=$(awk -v p="$p" 'index($0, p "/") == 1 || $0 == p' "$MAP" | wc -l)
  [ "$n" -eq 0 ] || { say "KEPT $t: $n symlinks resolve into it"; continue; }
  o=$(timeout 200 lsof +D "$p" 2>/dev/null); rc=$?
  [ "$rc" -ne 124 ] || { say "KEPT $t: lsof +D timed out (unknown)"; continue; }
  [ -z "$o" ] || { say "KEPT $t: open files: $(echo "$o" | sed -n 2p | cut -c1-160)"; continue; }
  b=$(df -BM --output=avail /home | tail -1 | tr -dc 0-9)
  ionice -c3 nice -n 19 rm -rf --one-file-system -- "$p"; r=$?
  sync -f "$D" 2>/dev/null
  a=$(df -BM --output=avail /home | tail -1 | tr -dc 0-9)
  say "DELETED $t rm=$r lsof=clean free_before=${b}M free_after=${a}M"
done
