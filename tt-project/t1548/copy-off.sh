#!/bin/bash
# t1548: copy the small result, log and driver files of FastH3's folders on a Beanfield box to blx04,
# before the folders are removed. Read-only on the box. Usage: copy-off.sh <alias>
set -u
A=$1
D=/home/smarton/fasth3/data/t1548-kept/$A
mkdir -p "$D"
rsync -a --prune-empty-dirs -e "ssh -o BatchMode=yes -o ConnectTimeout=15" \
  --exclude='/*/venv/' --exclude='/*/uv-cache/' --exclude='/*/hf-home/' --exclude='/*/dl-*/' \
  --exclude='/*/models/' --exclude='/*/cache/' --exclude='/*/tree/' --exclude='/*/tree-*/' \
  --exclude='/*/tt-metal-*/' --exclude='/*/seed.git/' --exclude='/*/seed/' --exclude='/*/py/' \
  --exclude='/*/vbench_cache/' --exclude='/*/src-*/' --exclude='/*/ship/' --exclude='/*/model/' \
  --exclude='/*/home/' --exclude='/*/slots/' --exclude='/fasth3-t1469/ref-s44/' \
  "$A:/mnt/raid/smarton/fasth3-*" "$D/"
rc=$?
echo "copy-off $A rc=$rc $(date -u +%H:%M:%SZ) files=$(find "$D" -type f | wc -l) size=$(du -sh "$D" | cut -f1)"
exit $rc
