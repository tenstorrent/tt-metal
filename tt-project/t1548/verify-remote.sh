#!/bin/bash
# t1548: read-only, fed to `bash -s` on a Beanfield box: FastH3's folders and processes left there.
echo "host $(hostname) at $(date -u +%H:%M:%SZ)"
echo "folders: $(ls -d /mnt/raid/smarton/fasth3-* 2>/dev/null | tr '\n' ' ')"
n=0
for p in /proc/[0-9]*; do
  c=$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null) || continue
  w=$(readlink "$p/cwd" 2>/dev/null)
  case "$c|$w" in *"/mnt/raid/smarton/fasth3-"*) echo "runs: ${p#/proc/} cwd=$w $c" | cut -c1-200; n=$((n+1));; esac
done
echo "FastH3 processes: $n"
