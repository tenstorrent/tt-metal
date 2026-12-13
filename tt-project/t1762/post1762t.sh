#!/bin/bash
# post1762t.sh: CPU reads of the dense-tail clips of task 1762 (message id 5339; label t1762dt-served).
# Run as: tt-project/harness/bin/fasth3-cpu bash tt-project/t1762/post1762t.sh   (one process at a time; resumes).
# Order: crf 23 re-encodes (x264 line of scripts/enc23.sh) -> text still-area flicker (t1700/flicker1634c.py, stock of
# the same seed as base; exported and crf 23) -> first+last windows (chat-run/first.py: sign text, leaves) -> marker
# READ-DONE -> background (t990/bgstab.py) -> BG-DONE -> pairs and flicker views -> POST1762T DONE.
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; PY=$R/python_env/bin/python
S=/home/smarton/fasth3/private/flash-still; D=/home/smarton/fasth3/data/flash-still; O=$D/out; E=$D/enc23
LAB=t1762dt-served; N=$O/$LAB; W=$S/rows/dt; L=$W/post.log; PIC=/home/smarton/fasth3/data/t1444/frames/ex4-first.png
F=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
X264="-c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
mkdir -p $W $E $S/pairs; now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
echo "$(now) post1762t starts" >> $L
for f in $N/$LAB-*.mp4; do
  [ -s "$f" ] || continue; b=$(basename "$f" .mp4); [ -s "$E/$b-crf23.mp4" ] && continue
  ffmpeg -nostdin -v error -y -threads 4 -i "$f" $X264 -an "$E/$b-crf23.tmp.mp4" && mv "$E/$b-crf23.tmp.mp4" "$E/$b-crf23.mp4" || echo "$(now) FAILED encode $b" >> $L
done
echo "$(now) encodes: $(ls $E | grep -c "^$LAB-")" >> $L
# text: stock of the same seed is the base (its own still area and the arm's own still area are both in the row)
for f in $N/$LAB-st1s-n243-f6-t-s4[23]-d[1-5].mp4 $N/$LAB-wst1s-n243-f6-t-s42.mp4; do
  [ -s "$f" ] || continue; b=$(basename "$f" .mp4); tok=${b#$LAB-}; s=$(echo "$tok" | sed -n 's/.*-s\(4[0-9]\).*/\1/p')
  st=t1762fl-served-st1s-n243-f6-t-s$s
  [ -s $W/flicker-$tok-crf23.json ] || $PY -I $P/t1700/flicker1634c.py $P/t1538 $W/flicker-$tok-crf23.json $E/$st-crf23.mp4 $E/$b-crf23.mp4 >> $L 2>&1 < /dev/null
  [ -s $W/flicker-$tok-export.json ] || $PY -I $P/t1700/flicker1634c.py $P/t1538 $W/flicker-$tok-export.json $O/t1762fl-served/$st.mp4 $f >> $L 2>&1 < /dev/null
  echo "$(now) flicker $tok done" >> $L
done
# first+last: the two fixed windows of first.py on each clip, crf 23 and as exported
for f in $N/$LAB-ex4s-n243-f6-e-s42*.mp4 $N/$LAB-wex4s-n243-f6-e-s42.mp4; do
  [ -s "$f" ] || continue; b=$(basename "$f" .mp4); tok=${b#$LAB-}
  [ -s $W/first-$tok-crf23.txt ] || { $PY -I /home/smarton/chat-run/first.py $PIC $E/$b-crf23.mp4 > $W/first-$tok-crf23.tmp 2>> $L < /dev/null && mv $W/first-$tok-crf23.tmp $W/first-$tok-crf23.txt; }
  [ -s $W/first-$tok-export.txt ] || { $PY -I /home/smarton/chat-run/first.py $PIC $f > $W/first-$tok-export.tmp 2>> $L < /dev/null && mv $W/first-$tok-export.tmp $W/first-$tok-export.txt; }
  echo "$(now) first $tok done" >> $L
done
echo "$(now) READ-DONE" >> $L
# background: text arms against stock of the same seed; first+last arms against the all-dense clip of the same job
: > $W/bg.pairs
for f in $N/$LAB-st1s-n243-f6-t-s4[23]-d[1-5].mp4; do
  [ -s "$f" ] || continue; tok=$(basename "$f" .mp4); tok=${tok#$LAB-}; s=$(echo "$tok" | sed -n 's/.*-s\(4[0-9]\).*/\1/p')
  echo "$tok $O/t1762fl-served/t1762fl-served-st1s-n243-f6-t-s$s.mp4 $f" >> $W/bg.pairs
done
A5=$N/$LAB-ex4s-n243-f6-e-s42-d5.mp4
if [ -s $A5 ]; then for t in ex4s-n243-f6-e-s42-d1 ex4s-n243-f6-e-s42-d2 ex4s-n243-f6-e-s42 ex4s-n243-f6-e-s42-d3 ex4s-n243-f6-e-s42-d4; do
  [ -s $N/$LAB-$t.mp4 ] && echo "$t $A5 $N/$LAB-$t.mp4" >> $W/bg.pairs
done; fi
if [ ! -s $W/bg.jsonl ] || [ "$(wc -l < $W/bg.jsonl)" != "$(wc -l < $W/bg.pairs)" ]; then
  $PY -I $P/t990/bgstab.py --pairs $W/bg.pairs --out $W/bg.tmp --viz $D/bgviz > $W/bg.log 2>&1 < /dev/null && mv $W/bg.tmp $W/bg.jsonl
fi
echo "$(now) BG-DONE rc $? rows $(wc -l < $W/bg.jsonl 2>/dev/null)" >> $L
# pairs (stock left, arm right, the difference under each) and flicker views (crf 23): functions of post-text.sh and
# flickview.sh with the arm's name as a fifth argument
sed -n '/^pair() {/,/^}/p' $S/scripts/post-text.sh | sed 's/arm 1 dense + 5 sparse tau 1.25 \$4/$5 $4/' > $W/pair.inc
sed -n '/^view() {/,/^}/p' $S/scripts/flickview.sh | sed 's/arm 1 dense + 5 sparse \$4/$5 $4/' > $W/view.inc
T="fontfile=$F:x=24:y=24:fontsize=44:fontcolor=white:box=1:boxcolor=black@0.6"
if [ "$(grep -c '\$5 \$4' $W/pair.inc)" = 1 ] && [ "$(grep -c '\$5 \$4' $W/view.inc)" = 1 ]; then
  . $W/pair.inc; . $W/view.inc
  for s in 42 43; do for d in 1 2; do
    [ $d = 1 ] && nm="sparse on 2-5" || nm="sparse on 2-4"
    st=t1762fl-served-st1s-n243-f6-t-s$s; a=$LAB-st1s-n243-f6-t-s$s-d$d
    [ -s $N/$a.mp4 ] || continue
    pair $S/pairs/tail-T$d-text-st1-s$s-stock-left-arm-right.mp4 $O/t1762fl-served/$st.mp4 $N/$a.mp4 "text st1 seed $s" "arm $nm"
    view $S/pairs/tail-T$d-flicker-view-text-st1-s$s.mp4 $E/$st-crf23.mp4 $E/$a-crf23.mp4 "text st1 seed $s crf 23" "arm $nm"
  done; done
  for d in 1 2; do
    [ $d = 1 ] && nm="sparse on 2-5" || nm="sparse on 2-4"
    a=$LAB-ex4s-n243-f6-e-s42-d$d; [ -s $N/$a.mp4 ] && [ -s $A5 ] || continue
    pair $S/pairs/tail-T$d-first-last-s42-stock-left-arm-right.mp4 $A5 $N/$a.mp4 "first+last seed 42" "arm $nm"
    view $S/pairs/tail-T$d-flicker-view-first-last-s42.mp4 $E/$LAB-ex4s-n243-f6-e-s42-d5-crf23.mp4 $E/$a-crf23.mp4 "first+last seed 42 crf 23" "arm $nm"
  done
else echo "$(now) pair/view functions not adapted: no pairs made" >> $L; fi
echo "$(now) POST1762T DONE" >> $L
