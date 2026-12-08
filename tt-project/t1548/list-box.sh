#!/bin/bash
# t1548: read-only list of FastH3's processes and folders on a Beanfield box. Runs on the box.
echo "HOST $(hostname) $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)"
echo "FOLDERS"
for d in /mnt/raid/smarton/fasth3-*; do
  [ -e "$d" ] || { echo "  none"; continue; }
  s=$(timeout 120 du -sxh "$d" 2>/dev/null | cut -f1); echo "  ${s:-?} $d"
done
echo "PROCS (user $(id -un); cwd, exe or args under a fasth3 folder, or args naming fasth3)"
n=0
for p in /proc/[0-9]*; do
  pid=${p#/proc/}
  [ "$(stat -c %U $p 2>/dev/null)" = "$(id -un)" ] || continue
  [ "$pid" = "$$" ] && continue
  cwd=$(readlink $p/cwd 2>/dev/null); exe=$(readlink $p/exe 2>/dev/null)
  args=$(tr '\0' ' ' < $p/cmdline 2>/dev/null | cut -c1-300)
  case "$cwd $exe $args" in
    *list-box*|*t1548*) continue;;
    *fasth3*|*FastH3*) ;;
    *) continue;;
  esac
  n=$((n+1))
  echo "  pid=$pid pgid=$(ps -o pgid= -p $pid | tr -d ' ') ppid=$(ps -o ppid= -p $pid | tr -d ' ') age_s=$(ps -o etimes= -p $pid | tr -d ' ') ni=$(ps -o ni= -p $pid | tr -d ' ') cpu=$(ps -o %cpu= -p $pid | tr -d ' ') cwd=$cwd args=$args"
done
echo "  count=$n"
echo "ALL-SMARTON-PROC-COUNT $(ps -u $(id -un) --no-headers | wc -l)"
