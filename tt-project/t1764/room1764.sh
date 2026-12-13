#!/bin/sh
# task 1764, on the lane, called by send1764.sh under the box lock when the lane has under 80 G free: removes the
# lossless frame files (.yuv, older than 3 h) of FINISHED FastH3 tasks 1712 (with task 1739's labels in its folder),
# 1700 and 1693, as task 1757 did under ledger entry 9929. Their clips, rows, records and logs stay. Only regular
# files of our own user inside FastH3's lane folder, on the same file system, that no process we can see has open.
# The list of what went is kept in t1764/removed-frames-<UTC time>.txt.
T=/mnt/raid/smarton/fasth3-c21u08; L=$T/t1764
LIST=$L/removed-frames-$(date -u +%Y%m%d-%H%M%S).txt
me=$(id -un)
: > $LIST
for d in $T/t1712/out $T/t1700/out $T/t1693/out; do
  [ -d "$d" ] && [ ! -L "$d" ] || continue
  find "$d" -xdev -type f -name '*.yuv' -path '*/frames/*' -user "$me" -mmin +180 -printf '%s %p\n' >> $LIST
done
n=$(wc -l < $LIST); gb=$(awk '{s+=$1} END {printf "%.1f", s/1e9}' $LIST)
open=0
if command -v lsof > /dev/null 2>&1; then
  open=$(lsof 2> /dev/null | grep -E "$T/(t1712|t1700|t1693)/out/.*\.yuv" | wc -l)
fi
if [ "$open" != 0 ]; then echo "FRAMES-FREED none: $open of these frame files are open in a process"; exit 4; fi
while read -r s p; do
  case $p in $T/t1712/out/*|$T/t1700/out/*|$T/t1693/out/*) rm -f -- "$p" ;; esac
done < $LIST
echo "FRAMES-FREED $n files, $gb GB; list $LIST; free now $(df -BG --output=avail $T | tail -1 | tr -dc 0-9) G"
