#!/bin/bash
# t1147: read-only: what the open tasks' data folders wrote after the first read ended (12:43 PST), and three look-ups.
D=/home/smarton/fasth3/data
T=/home/smarton/fasth3/tt-metal/tt-project/t1147/read-1202-1237
touch -d '2026-12-02 20:43:30 UTC' "$T/ref-1243"
for t in t1123 t1124 t1125 t1140 t1143 t1150 t1151 t1157 t1160 t1161 t1162 t1165 t1166; do
  [ -d "$D/$t" ] || continue
  timeout 60 find "$D/$t" -xdev -type f -cnewer "$T/ref-1243" -printf "$t\t%b\t%P\n"
done | awk -F'\t' '{split($3,a,"/"); k=$1"/"a[1]; s[k]+=$2*512} END{for(k in s) printf "%.2f\t%s\n", s[k]/2^30, k}' | sort -rn | head -12
echo "--- $(TZ=America/Los_Angeles date '+%H:%M:%S PST') free $(df -BG --output=avail /home | tail -1 | tr -dc 0-9) G"
echo '--- other copies of the 48 G text encoder file of t1125/comfy-models'
timeout 60 find /home/smarton/models "$D" -maxdepth 6 -name 'qwen3vl_32b_minimax_h3_bf16.safetensors' -printf '%s\t%y\t%p\t%l\n' 2>/dev/null
echo '--- yuv with an mp4 of the same stem beside it'
for o in t1151/out t1136/out; do
  n=0; m=0; for y in "$D/$o"/*.yuv; do [ -e "$y" ] || continue; n=$((n+1)); [ -e "${y%.yuv}.mp4" ] && m=$((m+1)); done; echo "$o: $n yuv, $m with mp4"
done
