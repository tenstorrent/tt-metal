#!/bin/bash
# task 1937: sizing of FastH3's folders on the data disk of yyz2-c21u08 (read only).
# One du at a time, nice 19, idle I/O class. Output: one file per folder beside this script.
set -u
here=$(cd "$(dirname "$0")" && pwd)
out=$here/sizing
mkdir -p "$out"
box=yyz2-c21u08
base=/mnt/raid/smarton
for f in fasth3-t1932 fasth3-t1859 c21u08-0100-1209 fasth3-t1895 fasth3-t1841 fasth3-score fasth3-t1735 fasth3-checks fasth3-t1792 cache fasth3-c21u08; do
  [ -s "$out/du-$f.txt" ] && continue
  timeout 1500 ssh -o BatchMode=yes -o ConnectTimeout=12 "$box" \
    "nice -n 19 ionice -c3 du -x -d3 -B1M '$base/$f' 2>&1" > "$out/du-$f.txt.part"
  rc=$?
  echo "$f rc=$rc $(date '+%H:%M:%S %Z')" >> "$out/du-log.txt"
  [ $rc -eq 0 ] && mv "$out/du-$f.txt.part" "$out/du-$f.txt"
done
echo "DU_DONE $(date '+%H:%M:%S %Z')" >> "$out/du-log.txt"
