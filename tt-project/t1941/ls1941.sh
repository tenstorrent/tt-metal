#!/bin/bash
# task 1941, read-only: task 1936's own items in FastH3's lane folder on om-f3-gbh02 (ledger 10846).
# run: ssh om-f3-gbh02 bash -s < ls1941.sh
# Follows no link: no -L, no stat of a link's target; link names are read with readlink / find -printf %l only.
set -u
T=/mnt/sulphur/fasth3
me=$(id -un)
echo "HOST $(hostname) user $me at $(TZ=America/Los_Angeles date '+%H:%M:%S %Z %m-%d')"
cd $T || exit 3
echo "TOP $(stat -c '%U %F' $T); $(df -BM --output=source,avail $T | tail -1)"
echo "== names with 1936 in the lane (depth <= 4)"
find . -xdev -maxdepth 4 -name '*1936*' -printf '%y %u %TY-%Tm-%Td %TH:%TM %p\n' | sort -k5
echo "== cache/dit/minimax-h3 and cache/t1936-aside"
ls -ld --time-style=long-iso cache/dit/minimax-h3/* cache/t1936-aside cache/t1936-aside/* 2>&1 | cut -c1-200
echo "== leaf name in out/t1936/rows.jsonl"
if [ -f out/t1936/rows.jsonl ]; then
  wc -l out/t1936/rows.jsonl
  grep -o 'comfy_pruned[A-Za-z0-9_]*' out/t1936/rows.jsonl | sort | uniq -c
  grep -o '"[a-z_]*leaf[a-z_]*": *"[^"]*"' out/t1936/rows.jsonl | sort | uniq -c | cut -c1-300
  grep -o '"[a-z_]*cache[a-z_]*": *"[^"]*"' out/t1936/rows.jsonl | sort | uniq -c | cut -c1-300
else echo "no out/t1936/rows.jsonl"; fi
item() {
  local p=$1
  if [ -L "$p" ]; then echo "ITEM $p IS-A-LINK -> $(readlink "$p")"; return; fi
  [ -e "$p" ] || { echo "ITEM $p missing"; return; }
  local kb nf nl nd no sp mo hl
  kb=$(timeout 120 du -sxk "$p" | cut -f1)
  nf=$(find "$p" -xdev -type f | wc -l); nl=$(find "$p" -xdev -type l | wc -l); nd=$(find "$p" -xdev -type d | wc -l)
  no=$(find "$p" -xdev ! -user "$me" | wc -l)
  sp=$(find "$p" -xdev ! -type f ! -type d ! -type l | wc -l)
  mo=$(findmnt -rn -o TARGET | grep -c -e "^$T/$p/" -e "^$T/$p\$")
  hl=$(find "$p" -xdev -type f -links +1 | wc -l)
  echo "ITEM $p kb=$kb files=$nf links=$nl dirs=$nd notours=$no special=$sp mounts=$mo hardlinked=$hl newest=$(find "$p" -xdev -printf '%TY-%Tm-%Td %TH:%TM\n' | sort | tail -1)"
  [ "$nl" -gt 0 ] && find "$p" -xdev -type l -printf '%l\n' | sed 's|/[^/]*$||' | sort | uniq -c | sort -rn | head -4 | cut -c1-260
}
echo "== items"
for p in in/drive_flash1936.py in/t1936 tasks/t1936*.env out/t1936* t1936 cache/t1936-aside cache/dit/minimax-h3/comfy_pruned_v1t*; do item "$p"; done
echo "== other tasks' env files and job scripts that name the leaf or 1936"
grep -l -e comfy_pruned_v1t -e 1936 tasks/*.env bin/* in/*.py 2>/dev/null | cut -c1-200
echo "== processes (args of every user; cwd and open files of user $me only: no sudo)"
ps -eo pid,user,etime,args | grep -E '/mnt/sulphur/fasth3|t1936|drive_flash' | grep -v -e 'grep -E' -e 'bash -s' | cut -c1-240
echo "open files of $me under the lane: $(lsof -u "$me" -Fn 2>/dev/null | grep -c "^n$T")"
for d in /proc/[0-9]*; do c=$(readlink "$d/cwd" 2>/dev/null); case "$c" in $T*) echo "cwd pid ${d#/proc/} $c";; esac; done
echo "== broker and lane state"
timeout 20 /usr/local/bin/tt-device-mcp status 2>&1 | sed 's/\x1b\[[0-9;]*[A-Za-z]//g' | grep -v '^ *$' | head -25 | cut -c1-200
echo "lane submit.state: $(cat submit.state 2>/dev/null | cut -c1-200)"
bin/hold-health.sh > /dev/null 2>&1; echo "bin/hold-health.sh rc=$? (0 = no job runs or waits)"
ls HOLD* 2>/dev/null
echo "LS_END"
