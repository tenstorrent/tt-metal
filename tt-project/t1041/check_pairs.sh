#!/bin/bash
# t1041: ffprobe check of each look pair against its sources. One line per seed, then PASS n of 20.
# duration within 0.2 s of the off clip, 1280 px wide, same frame count, audio packets equal to the off clip's.
SRC=/home/smarton/fasth3/data/t927/out_cam10_f243
OUT=/home/smarton/fasth3/private/t927-stepcache/look-10s
p() { ffprobe -v error "$@"; }
amd5() { nice -n 19 taskset -c 16-23 ffmpeg -nostdin -v error -i "$1" -map 0:a -c copy -f md5 - ; }
ok=0
for s in $(seq 0 19); do
  cam=cam1; [ $((s % 2)) -eq 1 ] && cam=cam2
  off=$SRC/t2v_${cam}_s${s}_off.mp4; on=$SRC/t2v_${cam}_s${s}_default.mp4; out=$OUT/pair_s$s.mp4
  [ -s "$out" ] || { echo "seed $s MISSING $out"; continue; }
  d0=$(p -show_entries format=duration -of csv=p=0 "$off"); d1=$(p -show_entries format=duration -of csv=p=0 "$on")
  d=$(p -show_entries format=duration -of csv=p=0 "$out")
  wh=$(p -select_streams v:0 -show_entries stream=width,height,nb_frames -of csv=p=0 "$out")
  f0=$(p -select_streams v:0 -show_entries stream=nb_frames -of csv=p=0 "$off")
  a=same; [ "$(amd5 "$off")" = "$(amd5 "$out")" ] || a=DIFFERS
  v=$(python3 -c "
import sys
d0,d1,d=map(float,sys.argv[1:4]); w,h,n=sys.argv[4].split(','); f0=sys.argv[5]
print('ok' if abs(d-d0)<=0.2 and abs(d-d1)<=0.2 and w=='1280' and n==f0 and sys.argv[6]=='same' else 'BAD')" "$d0" "$d1" "$d" "$wh" "$f0" "$a")
  [ "$v" = ok ] && ok=$((ok+1))
  echo "seed $s $v: duration $d s (off $d0, on $d1), video $wh (w,h,frames; off has $f0 frames), audio $a as off, $(stat -c %s "$out") bytes"
done
echo "PASS $ok of 20"
[ $ok -eq 20 ]
