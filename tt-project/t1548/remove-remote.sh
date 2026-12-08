#!/bin/bash
# t1548: runs on a Beanfield box (fed to `bash -s -- <folder names>`). Checks that no FastH3 process runs,
# then removes only the named FastH3 folders under /mnt/raid/smarton and lists what is left.
set -u
cd /mnt/raid/smarton || exit 3
n=0
for p in /proc/[0-9]*; do
  c=$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null) || continue
  w=$(readlink "$p/cwd" 2>/dev/null)
  case "$c|$w" in
    *"/mnt/raid/smarton/fasth3-"*) echo "still runs: ${p#/proc/} cwd=$w $c"; n=$((n+1));;
  esac
done
[ "$n" = 0 ] || { echo "not removing: $n FastH3 process(es) still run"; exit 4; }
for f in "$@"; do
  case "$f" in */*|*..*) echo "refuse: $f"; exit 5;; fasth3-?*) ;; *) echo "refuse: $f"; exit 5;; esac
done
bad=0
for f in "$@"; do
  if [ ! -e "/mnt/raid/smarton/$f" ] && [ ! -L "/mnt/raid/smarton/$f" ]; then echo "absent: $f"; continue; fi
  s=$(date +%s)
  rm -rf --one-file-system -- "/mnt/raid/smarton/$f"; rc=$?
  echo "removed $f rc=$rc in $(( $(date +%s) - s )) s at $(date -u +%H:%M:%SZ)"
  [ "$rc" = 0 ] || bad=1
done
echo "left: $(ls -d /mnt/raid/smarton/fasth3-* 2>/dev/null | tr '\n' ' ')"
[ -z "$(ls -d /mnt/raid/smarton/fasth3-* 2>/dev/null)" ] || bad=1
exit $bad
