#!/bin/bash
# t1147: read-only detail of the 12:37 PST disk read (big files of two open tasks' weight folders, frames by kind).
D=/home/smarton/fasth3/data
echo '--- t1125/comfy-models files over 500 M: bytes type links path -> link'
timeout 60 find "$D/t1125/comfy-models" -xdev \( -type f -o -type l \) -size +500M -printf '%s\t%y\t%n\t%P\t%l\n'
timeout 60 find "$D/t1125/comfy-models" -xdev -type l -printf 'link\t%P\t%l\n' | head -20
echo '--- t1123/h3-layout'
timeout 60 find "$D/t1123/h3-layout" -maxdepth 2 -printf '%s\t%y\t%P\t%l\n' | head -30
timeout 60 find "$D/t1123/h3-layout" -xdev -type f -size +500M -printf '%s\t%n\t%P\n' | head -30
echo '--- models/sulphur-3'
ls -laL /home/smarton/models/sulphur-3/ 2>&1 | head -12
ls -la /home/smarton/models/sulphur-3/h3-layout/ 2>&1 | head -12
for o in t1151/out t1136/out t1124/out; do
  echo "--- $o by extension (G, files)"
  timeout 60 find "$D/$o" -xdev -type f -printf '%b\t%f\n' | awk -F'\t' '{n=split($2,a,"."); e=(n>1)?a[n]:"none"; s[e]+=$1*512; c[e]++} END{for(e in s) if (s[e]>1e8) printf "%.2f\t%d\t%s\n", s[e]/2^30, c[e], e}' | sort -rn | head -6
done
