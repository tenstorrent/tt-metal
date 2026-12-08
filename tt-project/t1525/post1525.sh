#!/bin/bash
# Task 1525 post (CPU only, every process through fasth3-cpu, one at a time). After task 1509's post1509.sh.
#   post1525.sh pilot <K>   raw export of O's seed-43 clip of scene sc<K>, bgstab --one on it; prints
#                           "PILOT valid|invalid ..." and exits 0 | 1 (2: the check could not run). SCENE-1525.txt:
#                           valid when the row reads valid, cam_px >= 0.5 and static_frac >= 0.15.
#   post1525.sh all <K>     raw exports of every kept clip, the pair videos for the user (dense left, arm right,
#                           labelled, 1280 px wide, each clip's frame-difference x8 directly below), the x8
#                           difference of arm against dense, stills at frames 40/120/200, the swim pairs
#                           (t990/bgstab.py, rows by t1429/bgrows.py in BG.txt; the same pairs on the lossless frames'
#                           luma in BG-yplane.txt; SAME.txt: do the two renders of a pair differ at all) and the VBench
#                           list for fasth3-score.
# No table is made here: the rows are read after the look (RULE-1509.txt).
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$T/harness/bin/fasth3-cpu
MODE=${1:?pilot|all}; K=${2:?scene number}; SC=sc$K
D=/home/smarton/fasth3/data/t1525; R=$D/post-$SC; M5=$T/t1345/measure1345.py
FIRST=/home/smarton/fasth3/data/t1445/frames/ex4-first.png  # the export wants a picture argument; arm raw does not use it
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -r 24"
X8='lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255)'
TXT='x=8:y=8:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=4'
exec 8>&-; mkdir -p $R/{clips,tmp,log,stills,vb,bgviz,pairs}
lab() { case $1 in O) echo flashob$K ;; O2) echo flasho2b$K ;; S) echo flashsb$K ;; esac; }
raw() {  # raw <arm> <seed>: the raw mp4 of the lossless frames; prints its path
  local n=flash$1-${SC}s-n243-f6-t-s$2 y c
  y=$D/out/$(lab $1)/frames/$n.yuv; c=$R/clips/$n-raw.mp4
  [ -s $c ] || { [ -s $y ] && "$CPU" "$PY" -I $M5 export $y $FIRST $R/clips --arms raw >> $R/log/export.log 2>&1 < /dev/null; }
  [ -s $c ] && echo $c
}
if [ $MODE = pilot ]; then
  c=$(raw O 43) || { echo "PILOT failed: no raw export of O seed 43 (see $R/log/export.log)"; exit 2; }
  rm -f $R/pilot.json
  "$CPU" "$PY" $T/t990/bgstab.py --one $c --cell pilot-$SC --viz $R/bgviz > $R/pilot.json 2>> $R/log/bg.err < /dev/null
  [ -s $R/pilot.json ] || { echo "PILOT failed: bgstab wrote no row (see $R/log/bg.err)"; exit 2; }
  python3 - $R/pilot.json <<'EOF'
import json, sys
r = json.loads(open(sys.argv[1]).read().strip().splitlines()[-1])
ok = bool(r.get("valid")) and r.get("cam_px", 0) >= 0.5 and r.get("static_frac", 0) >= 0.15
print("PILOT %s: valid=%s cam_px=%s static_frac=%s swim_mean=%s why=%s" % ("valid" if ok else "invalid", r.get("valid"), r.get("cam_px"), r.get("static_frac"), r.get("swim_mean"), r.get("why", "")))
sys.exit(0 if ok else 1)
EOF
  exit $?
fi
[ $MODE = all ] || { echo "unknown mode $MODE"; exit 2; }
for s in 43 44 45; do for x in O O2 S; do raw $x $s > /dev/null || echo "MISSING raw clip $x seed $s"; done; done
name() { case $1 in O) echo "O dense" ;; O2) echo "O2 dense, drop rung" ;; S) echo "S speed defaults on" ;; esac; }
for s in 43 44 45; do
 a=$R/clips/flashO-${SC}s-n243-f6-t-s$s-raw.mp4
 for x in S O2; do
  b=$R/clips/flash$x-${SC}s-n243-f6-t-s$s-raw.mp4
  [ -s $a ] && [ -s $b ] || continue
  # the pair for the user: dense left, arm right; below each its own frame difference (frame minus the one before, absolute, x8)
  o=$R/pairs/s$s-O-left-$x-right.mp4
  [ -s $o ] || "$CPU" ffmpeg -v error -y -threads 4 -i $a -i $b -filter_complex "\
[0]format=gbrp,split[a0][a1];[1]format=gbrp,split[b0][b1];\
[a0]scale=640:366:flags=area,drawtext=text='$(name O)  seed $s':$TXT[at];\
[b0]scale=640:366:flags=area,drawtext=text='$(name $x)  seed $s':$TXT[bt];\
[a1]tblend=all_mode=difference,$X8,scale=640:366:flags=area,drawtext=text='O  frame minus the one before, x8':$TXT[ad];\
[b1]tblend=all_mode=difference,$X8,scale=640:366:flags=area,drawtext=text='$x  frame minus the one before, x8':$TXT[bd];\
[at][bt]hstack[top];[ad][bd]hstack[bot];[top][bot]vstack,format=yuv420p[v]" -map "[v]" $X264 -an $o < /dev/null
  # arm against dense, x8 (the look's second view), and stills: dense | arm | that difference
  d=$R/clips/pair-s$s-O-$x-diff.mp4
  [ -s $d ] || "$CPU" ffmpeg -v error -y -threads 4 -i $a -i $b -filter_complex "[0]format=gbrp[ga];[1]format=gbrp[gb];[ga][gb]blend=all_mode=difference,$X8,format=yuv420p[d]" -map "[d]" $X264 -an $d < /dev/null
  for f in 40 120 200; do
   [ -s $R/stills/s$s-O-$x-f$f.jpg ] || "$CPU" ffmpeg -v error -y -i $a -i $b -i $d -filter_complex "[0][1][2]hstack=3,select=eq(n\,$f),scale=1920:-2" -frames:v 1 $R/stills/s$s-O-$x-f$f.jpg < /dev/null
   [ -s $R/stills/s$s-O-$x-pair-f$f.jpg ] || "$CPU" ffmpeg -v error -y -i $o -vf "select=eq(n\,$f)" -frames:v 1 $R/stills/s$s-O-$x-pair-f$f.jpg < /dev/null
  done
 done
done
# swim pairs: dense (O) first, then the arm
P=$R/tmp/bg.pairs; : > $P
for s in 43 44 45; do for x in S O2; do
 [ -s $R/clips/flashO-${SC}s-n243-f6-t-s$s-raw.mp4 ] && [ -s $R/clips/flash$x-${SC}s-n243-f6-t-s$s-raw.mp4 ] && echo "s$s-${x}vO $R/clips/flashO-${SC}s-n243-f6-t-s$s-raw.mp4 $R/clips/flash$x-${SC}s-n243-f6-t-s$s-raw.mp4" >> $P; done; done
if [ ! -s $R/BG.txt ] && [ -s $P ]; then rm -f $R/tmp/bg.jsonl; "$CPU" "$PY" $T/t990/bgstab.py --pairs $P --out $R/tmp/bg.jsonl --viz $R/bgviz > /dev/null 2>> $R/log/bg.err < /dev/null && python3 $T/t1429/bgrows.py $R/tmp/bg.jsonl > $R/BG.txt; fi
# the same pairs on the lossless frames' luma (bgstab --yplane, task 1531; coordinator's update of 13:03 EST 12-08), beside the
# export reading above; and whether two renders differ at all (task 1519: two renders of one noise can be byte-equal)
yuv() { echo $D/out/$(lab $1)/frames/flash$1-${SC}s-n243-f6-t-s$2.yuv; }
mkdir -p $R/bgviz-y; PYL=$R/tmp/bg-y.pairs; : > $PYL
for s in 43 44 45; do for x in S O2; do
 [ -s $(yuv O $s) ] && [ -s $(yuv $x $s) ] && echo "s$s-${x}vO $(yuv O $s) $(yuv $x $s)" >> $PYL; done; done
if [ ! -s $R/BG-yplane.txt ] && [ -s $PYL ]; then rm -f $R/tmp/bg-y.jsonl; "$CPU" "$PY" $T/t990/bgstab.py --pairs $PYL --yplane --size 1344x768 --out $R/tmp/bg-y.jsonl --viz $R/bgviz-y > /dev/null 2>> $R/log/bg.err < /dev/null && python3 $T/t1429/bgrows.py $R/tmp/bg-y.jsonl > $R/BG-yplane.txt; fi
[ -s $R/SAME.txt ] || "$CPU" "$PY" $T/t1525/same1525.py $(for s in 43 44 45; do for x in S O2; do echo "s$s-${x}vO $(yuv O $s) $(yuv $x $s)"; done; done) > $R/SAME.txt 2>> $R/log/bg.err < /dev/null
# VBench list for fasth3-score --list
L=$R/vb/list; : > $L
for c in $R/clips/flash?*-${SC}s-n243-f6-t-s4?-raw.mp4; do [ -s $c ] || continue; n=$(basename $c -raw.mp4); echo "$c vb1525-$n subject_consistency,background_consistency,imaging_quality $R/vb/$n.log" >> $L; done
echo "post-done: $(ls $R/clips/flash*-raw.mp4 2>/dev/null | grep -c .) raw clips, $(ls $R/pairs/*.mp4 2>/dev/null | grep -c .) pairs, $(grep -c . $P) swim pairs, $(grep -c . $L) VBench lines"
