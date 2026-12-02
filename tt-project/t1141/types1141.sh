#!/bin/bash
# t1141: read-only. Bytes per first-level folder and file type in the data folder (hard links counted once).
D=/home/smarton/fasth3/data
nice -n 19 taskset -c 16-31 timeout 800 find "$D" -xdev -type f -printf '%i %s %P\n' 2>/dev/null | awk '
{ if (seen[$1]++) next; split($3,a,"/"); top=a[1]; n=$3; e="(none)"; if (match(n,/\.[A-Za-z0-9_]+$/)) e=substr(n,RSTART);
  s[top" "e]+=$2; c[top" "e]++ }
END { for (k in s) if (s[k]>=5e8) printf "%.1f G %s x%d\n", s[k]/2^30, k, c[k] }' | sort -rn
echo "types-end rc ${PIPESTATUS[0]}"
