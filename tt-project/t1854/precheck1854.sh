#!/bin/bash
# Task 1854: last checks before the removals on yyz2-d35u02 (read only on the box, nice 19, idle io).
# 1. the regular files of out, t1736 and t1812 on the box are still those of box-manifest.tsv (path and size);
# 2. the files never hashed are only t1736/ffmpeg (staged tool) and the 57 .yuv that need no copy (NOTES.md);
# 3. verify1854.sh: every hashed file is on blx04 with equal sha256.
# exit 0 and "PRECHECK: pass" only when all three hold.
set -u -o pipefail
cd "$(dirname "$0")"
LANE=/mnt/raid/smarton/fasth3-d35u02
bad=0
ttp lock --cpu yyz2-d35u02 -- ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d35u02 \
  "cd $LANE && nice -n 19 ionice -c 3 find out t1736 t1812 -path 't1812/tree-*' -prune -o -type f -printf '%s\t%p\n'" < /dev/null | LC_ALL=C sort > relist.now.tsv \
  || { echo "PRECHECK: the box list failed"; exit 2; }
awk -F'\t' '$1=="f" && $4 !~ /^t1735\// {print $3 "\t" $4}' box-manifest.tsv | LC_ALL=C sort > relist.manifest.tsv
if diff relist.manifest.tsv relist.now.tsv > relist.diff; then echo "PRECHECK: box files unchanged since the manifest ($(wc -l < relist.now.tsv))"
else echo "PRECHECK: box files CHANGED since the manifest: $(grep -c '^[<>]' relist.diff) lines in relist.diff"; bad=1; fi
cut -f2 relist.now.tsv | LC_ALL=C sort > now.paths
awk '{print $2}' box.sha256 | LC_ALL=C sort > hashed.paths
LC_ALL=C comm -23 now.paths hashed.paths > nothashed.txt
other=$(grep -v '^t1736/ffmpeg/' nothashed.txt | grep -vc '\.yuv$')
LC_ALL=C sort ../t1849/list-yuv.txt | LC_ALL=C comm -23 - <(LC_ALL=C sort list-yuv-lofi.txt) > yuv-nocopy.txt
yuvdiff=$(grep '\.yuv$' nothashed.txt | LC_ALL=C comm -3 - yuv-nocopy.txt | wc -l)
echo "PRECHECK: not hashed: $(grep -c '^t1736/ffmpeg/' nothashed.txt) ffmpeg tool files, $(grep -c '\.yuv$' nothashed.txt) yuv (expected $(wc -l < yuv-nocopy.txt), differing $yuvdiff), other $other"
[ "$other" = 0 ] && [ "$yuvdiff" = 0 ] || bad=1
./verify1854.sh || bad=1
[ $bad = 0 ] && { echo "PRECHECK: pass"; exit 0; }
echo "PRECHECK: FAIL"; exit 1
