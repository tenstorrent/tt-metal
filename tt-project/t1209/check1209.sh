#!/bin/bash
# t1209: copy of tt-project/t1206/check1206.sh that leaves out task 1209's own files (not 1206's). Read only; deletes nothing.
# Usage: check1206.sh <out dir with open-ids.txt> <absolute path under /home/smarton/fasth3/data/tN/>
# Exit 0: nothing names it (review the printed lines of open tasks that name the task folder);
# exit 3: an open file, a process, a symlink or a broker job names the path itself.
D=/home/smarton/fasth3/data
P=/home/smarton/fasth3/tt-metal/tt-project
O=${1:?out dir}; T=${2:?path}
case "$T" in "$D"/t[0-9]*/?*) ;; *) echo "CHECK refuses $T: not under $D/tN/"; exit 2;; esac
[ -d "$T" ] && [ ! -L "$T" ] || { echo "CHECK $T is not a real folder"; exit 2; }
tok=${T#$D/}; sub=${tok#*/}; tok=${tok%%/*}
bad=0
echo "CHECK $T at $(TZ=America/Los_Angeles date '+%F %T %Z'), /home free $(df -BM --output=avail /home | tail -1 | tr -dc 0-9) M"
ls -ld --time-style=long-iso "$T"; ls "$T" | head -8
echo "du: $(timeout 100 du -sxBM "$T" | cut -f1); files $(timeout 100 find "$T" -xdev -type f | wc -l); hard-linked files $(timeout 100 find "$T" -xdev -type f -links +1 | wc -l)"
echo "btrfs (total exclusive shared, bytes): $(timeout 120 btrfs filesystem du -s --raw "$T" 2>&1 | tail -1)"
# open tasks' files that name the task folder: every matching line, for the reader
open=$(awk '{print $1}' "$O/open-ids.txt")
re="(^|[^0-9A-Za-z])$tok([^0-9]|\$)"
echo "-- lines of open tasks' files naming $tok (this task's own left out):"
for id in $open; do
  [ "$id" = 1209 ] && continue
  for s in "$P/t$id" "$P"/worktrees/t"$id"*/tt-project/t"$id"* "$P"/worktrees/t"$id"*/NOTES.md; do
    [ -e "$s" ] && timeout 60 grep -rInE "$re" "$s" --exclude-dir=.git 2>/dev/null | cut -c1-260
  done
  [ -d "$D/t$id" ] && timeout 60 find "$D/t$id" -xdev -maxdepth 3 -type f -size -1024k \( -name '*.sh' -o -name '*.env' -o -name '*.json' -o -name '*.txt' -o -name '*.md' -o -name '*.py' -o -name '*.spec' \) -print0 2>/dev/null | xargs -0 -r grep -InE "$re" 2>/dev/null | cut -c1-260
done > "$O/check-lines.tmp"
grep -vE "$tok/(out|frames|dit_cache|comfy|cases|weights|check)" "$O/check-lines.tmp" | head -40
echo "   ($(wc -l < "$O/check-lines.tmp") lines in all; $(grep -cE "$tok/$sub([^-A-Za-z0-9]|\$)" "$O/check-lines.tmp") name $tok/$sub itself)"
grep -E "$tok/$sub([^-A-Za-z0-9]|\$)" "$O/check-lines.tmp" | head -5 | sed 's/^/   NAMED: /'
[ "$(grep -cE "$tok/$sub([^-A-Za-z0-9]|\$)" "$O/check-lines.tmp")" = 0 ] || bad=1
# symlinks in the data folder resolving into the path (fresh, depth 6)
n=0
for t in "$D"/*; do
  [ -d "$t" ] && [ ! -L "$t" ] || continue
  while read -r p; do r=$(readlink -m "$p"); case "$r" in "$T"|"$T"/*) case "$p" in "$T"/*) ;; *) echo "   LINK: $p -> $r"; n=$((n+1));; esac;; esac; done < <(timeout 60 find "$t" -xdev -maxdepth 4 -type l -newermt '2026-12-02 23:15:00 -0800' -print 2>/dev/null)
done
m=$(awk -F'\t' -v a="$T" 'index($2, a "/") == 1 || $2 == a' "$O/links-all.tsv" | grep -vc "^$T/")
echo "-- symlinks into it: $m in the scan of $(cat "$O/names.done"), $n made since (depth 4)"
[ "$m" = 0 ] && [ "$n" = 0 ] || bad=1
# processes whose command line or environment names it; open files
pr=$(grep -la -F "$T" /proc/[0-9]*/cmdline /proc/[0-9]*/environ 2>/dev/null | head -20)
me=$(for f in $pr; do pid=${f#/proc/}; pid=${pid%%/*}
  # the grep above and this script name the path themselves: a pid that is gone or is ours is not a finding
  [ -r /proc/$pid/cmdline ] || continue
  [ "$pid" = "$$" ] && continue
  c=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null); [ -n "$c" ] || continue
  case "$c" in *check1209.sh*) continue;; esac
  echo "$f: $(echo "$c" | cut -c1-160)"; done)
echo "-- processes naming it: ${me:-none}"
[ -z "$me" ] || bad=1
lo=$(timeout 100 lsof -n 2>/dev/null | grep -F "$T/" | head -3)
echo "-- open files under it: ${lo:-none}"
[ -z "$lo" ] || bad=1
# broker: a running or queued job stops the delete only if its command, or a file of its task's folder, names the path
st=$(timeout 40 tt-device-mcp status 2>/dev/null | sed -n '/^RUNNING/,/^RECENT/p')
[ -n "$st" ] || { echo "-- broker status not read"; bad=1; }
bj=$(echo "$st" | grep -E "fasth3" | head -8)
echo "-- running or queued FastH3 broker jobs: ${bj:-none}"
echo "$st" | grep -qE "$tok/$sub([^-A-Za-z0-9]|\$)" && { echo "   a job's command names $tok/$sub"; bad=1; }
for id in $(echo "$bj" | grep -oE 'tt-project/t[0-9]+' | grep -oE '[0-9]+$' | sort -u); do
  n=$(timeout 60 grep -rIlE "$tok/$sub([^-A-Za-z0-9]|\$)" "$P/t$id" 2>/dev/null | head -3)
  v=$(timeout 60 grep -rInE "=[\"']?$D/$tok[\"']?([;[:space:]]|\$)" "$P/t$id" 2>/dev/null | head -3)
  echo "   job of task $id: files naming $tok/$sub: ${n:-none}; variables set to $D/$tok: ${v:-none}"
  [ -z "$n$v" ] || bad=1
done
[ $bad = 0 ] && echo "CHECK ok: $T" || { echo "CHECK STOP: $T is named"; exit 3; }
