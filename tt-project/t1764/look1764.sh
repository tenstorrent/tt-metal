#!/bin/sh
# task 1764: read-only look at the lane's room (our own lane folder only). Run under ttp lock --cpu.
T=/mnt/raid/smarton/fasth3-c21u08
exec ssh -n -o BatchMode=yes -o ConnectTimeout=12 yyz2-c21u08 "
df -BG --output=avail,size,pcent $T | tail -1
echo CACHE; ls $T/cache/dit/minimax-h3/ | cut -c1-150
echo TOP; timeout 120 nice -n 19 du -x -s -BG $T/* 2>/dev/null | sort -rn | head -16
echo OUTS; timeout 120 nice -n 19 du -x -s -BG $T/t17*/out $T/out 2>/dev/null | sort -rn | head -12
echo AUDIO; ls $T/t1757/out/t1757v12-served | head -12 | tr '\n' ' '; find $T/t1757/out -maxdepth 3 \( -name '*.wav' -o -name '*.flac' -o -name '*.mp4' -o -name '*.npy' -o -name '*.pt' \) | head -6
echo OLDYUV; find $T -xdev -name '*.yuv' -mmin +180 -printf '%s %h\n' 2>/dev/null | awk '{s[\$2]+=\$1} END{for(d in s) printf \"%.1f G %s\n\", s[d]/1e9, d}' | sort -rn | head -12
"
