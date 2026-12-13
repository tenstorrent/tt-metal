#!/bin/bash
# Task 1762: removes this task's lossless frame files (.yuv under out/*/frames/, about 4.5 GB) on yyz2-c21u08,
# under the box's lock (CPU-only step). The exports, results and logs stay; they are also on blx04 under
# /home/smarton/fasth3/data/flash-still/out. Ledger entry #9954 covers the folder.
BOX=yyz2-c21u08
X=/mnt/raid/smarton/fasth3-c21u08/t1762
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
LOG=/home/smarton/fasth3/data/flash-still/clean.log
say() { echo "$(TZ=America/Los_Angeles date +'%H:%M:%S PST') $*" >> $LOG; }
n=0
while :; do
  say "clean try $((n+1))"
  ttp lock --cpu --timeout 900 $BOX -- $SSH $BOX "find $X/out -path '*/frames/*.yuv' -type f -user \"\$(id -un)\" -print -delete | wc -l; df -BG --output=avail /mnt/raid | tail -n 1" >> $LOG 2>&1; rc=$?
  if [ $rc -eq 75 ] || [ $rc -eq 255 ]; then n=$((n+1)); [ $n -ge 8 ] && break; say "rc $rc (lock busy or ssh)"; sleep 60; continue; fi
  break
done
say "CLEAN END rc $rc"
exit $rc
