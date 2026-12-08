#!/bin/bash
# Task 1509 post (CPU only): raw export, x8 difference video, page, stills 40/120/200, swim pairs, VBench list.
T=/home/smarton/fasth3/tt-metal/tt-project; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$T/harness/bin/fasth3-cpu
D=/home/smarton/fasth3/data/t1509; R=$D/post; M5=$T/t1345/measure1345.py
FIRST=/home/smarton/fasth3/data/t1445/frames/ex4-first.png
DIFF='format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -r 24"
exec 8>&-; mkdir -p $R/{clips,tmp,log,stills,vb,bgviz}
for lab in flasho251 flasho51 flashs51; do
 for y in $D/out/$lab/frames/flash*-mos-n243-f6-t-s4?.yuv; do
  n=$(basename $y .yuv); c=$R/clips/$n-raw.mp4
  [ -s $c ] || "$CPU" "$PY" -I $M5 export $y $FIRST $R/clips --arms raw >> $R/log/export.log 2>&1 </dev/null
  [ -s $c ] || { echo "FAILED export $n"; continue; }
 done
done
for s in 45 46; do
 for p in "O S" "O O2"; do set -- $p
  a=$R/clips/flash$1-mos-n243-f6-t-s$s-raw.mp4; b=$R/clips/flash$2-mos-n243-f6-t-s$s-raw.mp4
  [ -s $a ] && [ -s $b ] || continue
  o=$R/clips/pair-s$s-$1-$2
  [ -s $o-diff.mp4 ] || "$CPU" ffmpeg -v error -y -threads 4 -i $a -i $b -filter_complex "[0]format=gbrp[ga];[1]format=gbrp[gb];[ga][gb]blend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p[d]" -map "[d]" $X264 -an $o-diff.mp4 </dev/null
  for f in 40 120 200; do
   [ -s $R/stills/s$s-$1-$2-f$f.jpg ] || "$CPU" ffmpeg -v error -y -i $a -i $b -i $o-diff.mp4 -filter_complex "[0][1][2]hstack=3,select=eq(n\,$f),scale=1920:-2" -frames:v 1 $R/stills/s$s-$1-$2-f$f.jpg </dev/null
  done
 done
done
# swim pairs
P=$R/tmp/bg.pairs; : > $P
for s in 45 46; do for x in S O2; do
 [ -s $R/clips/flash$x-mos-n243-f6-t-s$s-raw.mp4 ] && echo "s$s:${x}vO $R/clips/flashO-mos-n243-f6-t-s$s-raw.mp4 $R/clips/flash$x-mos-n243-f6-t-s$s-raw.mp4" >> $P; done; done
C=/home/smarton/fasth3/data/t1465/post/clips
echo "s42:O2vO $C/flashO-mos-n243-f6-t-s42-raw.mp4 $R/clips/flashO2-mos-n243-f6-t-s42-raw.mp4" >> $P
if [ ! -s $R/BG.txt ]; then rm -f $R/tmp/bg.jsonl; "$CPU" "$PY" $T/t990/bgstab.py --pairs $P --out $R/tmp/bg.jsonl --viz $R/bgviz > /dev/null 2>> $R/log/bg.err < /dev/null && python3 $T/t1429/bgrows.py $R/tmp/bg.jsonl > $R/BG.txt; fi
# vbench list
L=$R/vb/list; : > $L
for c in $R/clips/flash?*-mos-n243-f6-t-s4?-raw.mp4; do n=$(basename $c -raw.mp4); echo "$c vb1509-$n subject_consistency,background_consistency,imaging_quality $R/vb/$n.log" >> $L; done
echo post-done
