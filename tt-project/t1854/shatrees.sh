#!/bin/bash
# Task 1854: sha256 of the two staged code trees in t1812 on yyz2-d35u02 (read only, nice 19, idle io).
# usage: shatrees.sh <output file>
set -u
OUT=$1
LANE=/mnt/raid/smarton/fasth3-d35u02
ttp lock --cpu yyz2-d35u02 -- ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=30 yyz2-d35u02 \
  "cd $LANE/t1812 && find tree-232250cdd29c tree-7e3cde4ae487 -type f -print0 | nice -n 19 ionice -c 3 xargs -0 sha256sum" < /dev/null > "$OUT.part"
rc=$?
[ $rc -eq 0 ] && mv "$OUT.part" "$OUT" && echo "SHA_TREES_OK $(wc -l < "$OUT") files" && exit 0
echo "SHA_TREES_FAIL rc=$rc"; exit 1
