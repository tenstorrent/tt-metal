#!/bin/bash
# survey1780.sh: read-only look at task 1762's three folders on yyz2-c21u08 (task 1780, step 1 and the checks of
# message id 5106). Run on the box: ssh yyz2-c21u08 bash -s < survey1780.sh. Changes nothing.
set -u
T=/mnt/raid/smarton/fasth3-c21u08
D1=$T/t1762; D2=$T/t1758/in-t3dev.list-e09c0c18; D3=$T/t1758/out/in-t3dev.list-e09c0c18
echo "host $(hostname) user $(id -un) at $(date '+%F %T %Z') load $(cut -d' ' -f1-3 /proc/loadavg)"
df -h /mnt/raid | tail -1
for d in "$D1" "$D2" "$D3"; do
  echo "== $d"
  if [ ! -e "$d" ] && [ ! -L "$d" ]; then echo "absent"; continue; fi
  [ -L "$d" ] && { echo "IS-A-SYMLINK -> $(readlink "$d")"; continue; }
  echo "size: $(timeout 120 du -sxh "$d" 2>/dev/null | cut -f1) files: $(timeout 120 find "$d" -xdev -type f | wc -l)"
  echo "not ours: $(timeout 120 find "$d" -xdev ! -user "$(id -un)" | wc -l)"
  echo "symlinks: $(timeout 120 find "$d" -xdev -type l | wc -l)"
  timeout 120 find "$d" -xdev -type l -printf '  %p -> %l\n' | head -20
  echo "mount points inside: $(findmnt -rn -o TARGET | grep -c "^$d\(/\|\$\)")"
  echo "other device inside: $(timeout 120 find "$d" ! -xdev -maxdepth 0 >/dev/null 2>&1; timeout 120 find "$d" -type d -printf '%D\n' 2>/dev/null | sort -u | wc -l) device id(s)"
  echo "top level:"; ls -la "$d" | head -30
done
echo "== processes whose command line names one of the folders (every user)"
ps -eo user:12,pid,etimes,args | grep -E 'fasth3-c21u08/t1762|in-t3dev\.list-e09c0c18' | grep -v -E 'grep -E|survey1780' | cut -c1-300
echo "== our processes with cwd, exe or an open file inside"
for p in /proc/[0-9]*; do
  [ -O "$p" ] || continue
  for l in "$p/cwd" "$p/exe" "$p"/fd/*; do
    t=$(readlink "$l" 2>/dev/null) || continue
    case $t in "$D1"|"$D1"/*|"$D2"|"$D2"/*|"$D3"|"$D3"/*) echo "  pid ${p#/proc/} $l -> $t";; esac
  done
done
echo "== processes of other users (cwd and files not readable without root; command lines above)"
ps -eo user= | sort | uniq -c | tr '\n' ' '; echo
echo "== files on the box that name a folder (bin tasks jobs of the lane; other task folders' scripts)"
timeout 120 grep -rIlE 'fasth3-c21u08/t1762|/t1762/|/t1762\b|in-t3dev\.list-e09c0c18' "$T/bin" "$T/tasks" "$T/jobs" 2>/dev/null | head -40
for x in "$T"/t17[7-9][0-9] "$T"/t18[0-9][0-9] /mnt/raid/smarton/fasth3-t1792; do
  [ -d "$x" ] || continue
  echo "-- $x ($(stat -c %y "$x" | cut -c1-16))"
  timeout 60 grep -IlE 't1762|in-t3dev\.list-e09c0c18' "$x"/*.sh "$x"/*.py "$x"/*.env "$x"/bin/* "$x"/tasks/* "$x"/jobs/* 2>/dev/null | head -20
done
echo "== lane folder top level"; ls "$T" | tr '\n' ' '; echo
echo "== t1758 top level"; ls -la "$T/t1758" | head -30
echo "== hard links: tree in t1762 against t1757 and t1779"
for f in "$D1"/tree-3dba04a274bc; do [ -d "$f" ] && echo "t1762 tree: $(timeout 60 find "$f" -xdev -type f -links 1 | wc -l) file(s) with one link, $(timeout 60 find "$f" -xdev -type f -links +1 | wc -l) with more"; done
ls -d "$T"/t1757/tree-* "$T"/t1779/tree-* "$T"/t1781/tree-* 2>/dev/null
echo "== recently read or written inside t1762 (last 6 h)"
timeout 120 find "$D1" -xdev -type f \( -mmin -360 -o -amin -360 \) 2>/dev/null | head -10
echo "newest change inside t1762: $(timeout 120 find "$D1" -xdev -type f -printf '%T+ %p\n' 2>/dev/null | sort | tail -1)"
echo SURVEY-END
