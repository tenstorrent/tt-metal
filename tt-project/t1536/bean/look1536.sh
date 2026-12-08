#!/bin/bash
# look1536.sh: one read-only look at a CPU host, run as `ssh HOST bash -s < look1536.sh`. It touches no process.
# otherref: FastH3 reference renders that are not task 1536's, and any process of another task's folder
# /mnt/raid/smarton/fasth3-t<N> (its staging, set-up or render). big: processes over 6 GB that are neither
# FastH3's (command line or working folder under /mnt/raid/smarton/fasth3-*, /home/smarton/fasth3-ref*) nor weka's.
r=0; [ -d /mnt/raid/smarton ] && [ -w /mnt/raid/smarton ] && mountpoint -q /mnt/raid && r=1
mem=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
disk=$(df -BG --output=avail /mnt/raid 2> /dev/null | tail -n 1 | tr -dc 0-9)
ref=0; big=
for d in /proc/[0-9]*; do
  c=$( { tr "\\0" " " < $d/cmdline; } 2> /dev/null) || continue
  [ -n "$c" ] || continue
  w=$(readlink $d/cwd 2> /dev/null)
  case "$c $w" in *fasth3-t1536*) continue ;; esac
  if [[ $c =~ ref1[0-9]{3}\.py ]] || [[ "$c $w" =~ /mnt/raid/smarton/fasth3-t[0-9]+ ]]; then ref=$((ref + 1)); fi
  rss=$(awk '/^VmRSS:/ {print $2}' $d/status 2> /dev/null)
  [ "${rss:-0}" -gt 6000000 ] || continue
  case "$c $w" in */mnt/raid/smarton/fasth3-*|*/home/smarton/fasth3-ref*) continue ;; esac
  n=$(cat $d/comm 2> /dev/null); case $n in weka*) continue ;; esac
  big="$big${d#/proc/}:$n "
done
echo "host=$(hostname -s) raid=$r mem=${mem:-0} disk=${disk:-0} otherref=$ref cpus=$(nproc --all) big=[$big]"
