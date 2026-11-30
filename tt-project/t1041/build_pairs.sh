#!/bin/bash
# t1041: side-by-side look pairs for the base H3 step cache, 10 s text, 20 camera seeds.
# Left = cache off, right = cache on (the default), each half 640 px wide and labelled, left clip's sound.
# Usage: build_pairs.sh [seed ...]   (no seeds = all 20; a pair already built is skipped)
# Host CPU only, through fasth3-cpu (nice 19, CPUs 16-23, 4 threads).
SRC=/home/smarton/fasth3/data/t927/out_cam10_f243
OUT=/home/smarton/fasth3/private/t927-stepcache/look-10s
CPU=$(cd "$(dirname "$0")/../harness/bin" && pwd)/fasth3-cpu
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf
mkdir -p "$OUT"
[ $# -ge 1 ] || set -- $(seq 0 19)
rc=0
for s in "$@"; do
  cam=cam1; [ $((s % 2)) -eq 1 ] && cam=cam2
  off=$SRC/t2v_${cam}_s${s}_off.mp4; on=$SRC/t2v_${cam}_s${s}_default.mp4
  out=$OUT/pair_s$s.mp4
  [ -s "$off" ] && [ -s "$on" ] || { echo "MISSING seed $s: $off or $on"; rc=1; continue; }
  [ -s "$out" ] && { echo "have $out"; continue; }
  dt="fontfile=$FONT:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=6:x=10:y=10"
  "$CPU" ffmpeg -nostdin -hide_banner -loglevel error -y -threads 4 -i "$off" -threads 4 -i "$on" \
    -filter_complex_threads 4 -filter_complex \
    "[0:v]scale=640:-2,drawtext=text='cache off   seed $s':$dt[l];[1:v]scale=640:-2,drawtext=text='cache on   seed $s':$dt[r];[l][r]hstack=inputs=2[v]" \
    -map "[v]" -map 0:a -c:v libx264 -crf 23 -preset medium -pix_fmt yuv420p -threads 4 \
    -c:a copy -movflags +faststart -f mp4 "$out.part" \
    && mv "$out.part" "$out" && echo "built $out" || { echo "FAILED seed $s"; rm -f "$out.part"; rc=1; }
done
exit $rc
