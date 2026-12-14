#!/bin/bash
# Task 1854: sha256 of FastH3's own result files on yyz2-d35u02 (read only, nice 19, idle io).
# usage: shabox.sh <list of paths relative to the lane folder> <output file>
set -u
LIST=$1; OUT=$2
LANE=/mnt/raid/smarton/fasth3-d35u02
ttp lock --cpu yyz2-d35u02 -- ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=30 yyz2-d35u02 \
  "cd $LANE && nice -n 19 ionice -c 3 xargs -d '\n' sha256sum" < "$LIST" > "$OUT.part"
rc=$?
[ $rc -eq 0 ] && [ "$(wc -l < "$OUT.part")" -eq "$(wc -l < "$LIST")" ] && mv "$OUT.part" "$OUT" && echo "SHA_BOX_OK $(wc -l < "$OUT") files" && exit 0
echo "SHA_BOX_FAIL rc=$rc lines=$(wc -l < "$OUT.part") of $(wc -l < "$LIST")"; exit 1
