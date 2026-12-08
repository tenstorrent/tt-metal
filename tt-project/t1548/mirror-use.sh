#!/bin/bash
# t1548: read-only, fed to `bash -s` on yyz2-d26u02: does anything use ttp's check mirror of change 8192?
M=/home/smarton/.tt-project/check-mirrors/ca47aa50289a6761.git
K=ca47aa50289a6761
echo "host $(hostname) at $(date -u +%H:%M:%SZ)"
echo "mirror: $(readlink -f "$M") size $(timeout 20 du -sh "$M" 2>/dev/null | cut -f1) worktrees: $(ls "$M/worktrees" 2>/dev/null | wc -l)"
n=0
for p in /proc/[0-9]*; do
  [ "${p#/proc/}" = "$$" ] && continue
  c=$( (tr '\0' ' ' < "$p/cmdline") 2>/dev/null) || continue
  w=$(readlink "$p/cwd" 2>/dev/null)
  case "$c $w" in *"$K"*|*check-mirrors*|*ttproject-cache*) n=$((n+1)); echo "uses: ${p#/proc/} cwd=$w $(echo "$c" | cut -c1-120)";; esac
done
echo "processes that name the mirror or the cache: $n"
a=0
for f in /tmp/*/.git/objects/info/alternates /tmp/*/*/.git/objects/info/alternates /mnt/raid/smarton/tmp/*/.git/objects/info/alternates /mnt/raid/smarton/tmp/*/*/.git/objects/info/alternates; do
  [ -f "$f" ] && grep -q "$K" "$f" 2>/dev/null && { a=$((a+1)); echo "checkout on the mirror: $f ($(stat -c %y "$f" | cut -c1-16))"; }
done
echo "checkouts that borrow the mirror's objects: $a"
echo "check runs of the account now: $(ls -d /tmp/ttp-check* /mnt/raid/smarton/tmp/ttp-check* 2>/dev/null | wc -l)"
