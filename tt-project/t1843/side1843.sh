#!/bin/bash
# t1843: the video rel column (or stream $S: t, a, v) of several rows tables side by side, one line a point.
#   side1843.sh [-s v] T-a.txt T-b.txt ...
S=v; [ "$1" = -s ] && { S=$2; shift 2; }
first=1
for f in "$@"; do
  awk -v s=$S '/^(CMPBLK|inputs)/ {next} NF>0 { r="-"; for (i=2; i<=NF; i++) if ($i==s) { r=$(i+2) } ; print $1, r }' "$f" > /mnt/raid/smarton/fasth3-t1843/cmp/.side.$$.$first 2> /dev/null || exit 1
  first=$((first + 1))
done
awk '{ k=$1; if (!(k in seen)) { order[++n]=k; seen[k]=1 } v[k]=v[k] " " $2 } END { for (i=1; i<=n; i++) printf "%s%s|", order[i], v[order[i]]; print "" }' /mnt/raid/smarton/fasth3-t1843/cmp/.side.$$.* | sed 's/block//g'
rm -f /mnt/raid/smarton/fasth3-t1843/cmp/.side.$$.*
