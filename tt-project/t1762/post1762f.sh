#!/bin/bash
# post1762f.sh: CPU reads of the full-lines clips of candidate T2 (forward 1 dense, 2-4 sparse, 5-6 dense) of task 1762
# (message id 5339, step S5; label t1762df-served, with the cafe-prompt and seed-42 first+last clips of t1762dt-served).
# Run as: tt-project/harness/bin/fasth3-cpu bash tt-project/t1762/post1762f.sh   (one process at a time; resumes).
# Order: crf 23 re-encodes (x264 line of scripts/enc23.sh; ours and Console's) -> text still-area flicker
# (t1700/flicker1634c.py, stock of the same seed as base; exported and crf 23; Console's clip on its own still area) ->
# first+last windows and brightness row (chat-run/first.py) -> READ-DONE -> background (t990/bgstab.py) -> BG-DONE ->
# pairs, flicker views and frame sheets -> POST1762F DONE.
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; PY=$R/python_env/bin/python
S=/home/smarton/fasth3/private/flash-still; D=/home/smarton/fasth3/data/flash-still; O=$D/out; E=$D/enc23
LAB=t1762df-served; N=$O/$LAB; DT=$O/t1762dt-served; W=$S/rows/df; L=$W/post.log; PIC=/home/smarton/fasth3/data/t1444/frames/ex4-first.png
CT=$D/console-text/clips; F=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
X264="-c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
mkdir -p $W $E $S/pairs $S/sheets; now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
echo "$(now) post1762f starts" >> $L
for f in $N/$LAB-*.mp4 $CT/ttc-lx-st[23]s-t-s4[23]*/ttc-lx-*.mp4; do
  [ -s "$f" ] || continue; b=$(basename "$f" .mp4); [ -s "$E/$b-crf23.mp4" ] && continue
  ffmpeg -nostdin -v error -y -threads 4 -i "$f" $X264 -an "$E/$b-crf23.tmp.mp4" && mv "$E/$b-crf23.tmp.mp4" "$E/$b-crf23.mp4" || echo "$(now) FAILED encode $b" >> $L
done
echo "$(now) encodes: $(ls $E | grep -c "^$LAB-") ours, $(ls $E | grep -c '^ttc-lx-st[23]s') Console" >> $L
# text: stock of the same seed is the base (its own still area and the arm's own still area are both in the row)
for f in $N/$LAB-st[23]s-n243-f6-t-s4[23]-d[25].mp4; do
  [ -s "$f" ] || continue; b=$(basename "$f" .mp4); tok=${b#$LAB-}; s=$(echo "$tok" | sed -n 's/.*-s\(4[0-9]\).*/\1/p'); c=${tok%%s-*}
  st=t1762fl-served-${c}s-n243-f6-t-s$s
  [ -s $W/flicker-$tok-crf23.json ] || $PY -I $P/t1700/flicker1634c.py $P/t1538 $W/flicker-$tok-crf23.json $E/$st-crf23.mp4 $E/$b-crf23.mp4 >> $L 2>&1 < /dev/null
  [ -s $W/flicker-$tok-export.json ] || $PY -I $P/t1700/flicker1634c.py $P/t1538 $W/flicker-$tok-export.json $O/t1762fl-served/$st.mp4 $f >> $L 2>&1 < /dev/null
  echo "$(now) flicker $tok done" >> $L
done
# Console's clips of the library and doorstep prompts: the clip's own still area (stock is only the measure's base clip)
for c in st2 st3; do for s in 42 43; do
  n=ttc-lx-${c}s-t-s$s; [ -s $CT/$n/$n.mp4 ] || n=${n}r2; f=$CT/$n/$n.mp4; st=t1762fl-served-${c}s-n243-f6-t-s$s
  [ -s $f ] && [ -s $E/$n-crf23.mp4 ] || { echo "$(now) no Console clip $c s$s" >> $L; continue; }
  [ -s $W/flicker-console-$c-s$s-crf23.json ] || $PY -I $P/t1700/flicker1634c.py $P/t1538 $W/flicker-console-$c-s$s-crf23.json $E/$st-crf23.mp4 $E/$n-crf23.mp4 >> $L 2>&1 < /dev/null
  [ -s $W/flicker-console-$c-s$s-export.json ] || $PY -I $P/t1700/flicker1634c.py $P/t1538 $W/flicker-console-$c-s$s-export.json $O/t1762fl-served/$st.mp4 $f >> $L 2>&1 < /dev/null
  echo "$(now) Console flicker $c s$s done ($n)" >> $L
done; done
# first+last: the two fixed windows and the brightness row of first.py on each clip, crf 23 and as exported
for f in $N/$LAB-ex4s-n243-f6-e-s4[34]-d[25].mp4; do
  [ -s "$f" ] || continue; b=$(basename "$f" .mp4); tok=${b#$LAB-}
  [ -s $W/first-$tok-crf23.txt ] || { $PY -I /home/smarton/chat-run/first.py $PIC $E/$b-crf23.mp4 > $W/first-$tok-crf23.tmp 2>> $L < /dev/null && mv $W/first-$tok-crf23.tmp $W/first-$tok-crf23.txt; }
  [ -s $W/first-$tok-export.txt ] || { $PY -I /home/smarton/chat-run/first.py $PIC $f > $W/first-$tok-export.tmp 2>> $L < /dev/null && mv $W/first-$tok-export.tmp $W/first-$tok-export.txt; }
  echo "$(now) first $tok done" >> $L
done
echo "$(now) READ-DONE" >> $L
# background: text T2 against stock of the same seed; first+last T2 against the all-dense clip of the same job
: > $W/bg.pairs
for f in $N/$LAB-st[23]s-n243-f6-t-s4[23]-d2.mp4; do
  [ -s "$f" ] || continue; tok=$(basename "$f" .mp4); tok=${tok#$LAB-}; s=$(echo "$tok" | sed -n 's/.*-s\(4[0-9]\).*/\1/p'); c=${tok%%s-*}
  echo "$tok $O/t1762fl-served/t1762fl-served-${c}s-n243-f6-t-s$s.mp4 $f" >> $W/bg.pairs
done
for s in 43 44; do
  [ -s $N/$LAB-ex4s-n243-f6-e-s$s-d5.mp4 ] && [ -s $N/$LAB-ex4s-n243-f6-e-s$s-d2.mp4 ] && echo "ex4s-n243-f6-e-s$s-d2 $N/$LAB-ex4s-n243-f6-e-s$s-d5.mp4 $N/$LAB-ex4s-n243-f6-e-s$s-d2.mp4" >> $W/bg.pairs
done
if [ ! -s $W/bg.jsonl ] || [ "$(wc -l < $W/bg.jsonl)" != "$(wc -l < $W/bg.pairs)" ]; then
  $PY -I $P/t990/bgstab.py --pairs $W/bg.pairs --out $W/bg.tmp --viz $D/bgviz > $W/bg.log 2>&1 < /dev/null && mv $W/bg.tmp $W/bg.jsonl
fi
echo "$(now) BG-DONE rc $? rows $(wc -l < $W/bg.jsonl 2>/dev/null)" >> $L
# pairs (stock left, arm right, the difference under each), flicker views (crf 23) and frame sheets (8, 60, 120, 180, 240)
sed -n '/^pair() {/,/^}/p' $S/scripts/post-text.sh | sed 's/arm 1 dense + 5 sparse tau 1.25 \$4/$5 $4/' > $W/pair.inc
sed -n '/^view() {/,/^}/p' $S/scripts/flickview.sh | sed 's/arm 1 dense + 5 sparse \$4/$5 $4/' > $W/view.inc
T="fontfile=$F:x=24:y=24:fontsize=44:fontcolor=white:box=1:boxcolor=black@0.6"
nm="sparse on 2-4"
if [ "$(grep -c '\$5 \$4' $W/pair.inc)" = 1 ] && [ "$(grep -c '\$5 \$4' $W/view.inc)" = 1 ]; then
  . $W/pair.inc; . $W/view.inc
  for c in st2 st3; do for s in 42 43; do
    st=t1762fl-served-${c}s-n243-f6-t-s$s; a=$LAB-${c}s-n243-f6-t-s$s-d2
    [ -s $N/$a.mp4 ] || continue
    [ -s $S/pairs/tail-T2-text-$c-s$s-stock-left-arm-right.mp4 ] || pair $S/pairs/tail-T2-text-$c-s$s-stock-left-arm-right.mp4 $O/t1762fl-served/$st.mp4 $N/$a.mp4 "text $c seed $s" "arm $nm"
    [ -s $S/pairs/tail-T2-flicker-view-text-$c-s$s.mp4 ] || view $S/pairs/tail-T2-flicker-view-text-$c-s$s.mp4 $E/$st-crf23.mp4 $E/$a-crf23.mp4 "text $c seed $s crf 23" "arm $nm"
    [ -s $S/sheets/tail-T2-text-$c-s$s.jpg ] || $PY -I $P/t1762/sheet1762t.py $S/sheets/tail-T2-text-$c-s$s.jpg $O/t1762fl-served/$st.mp4 $N/$a.mp4 "T2 $nm" >> $L 2>&1 || echo "$(now) FAILED sheet $c $s" >> $L
  done; done
  for s in 43 44; do
    a=$LAB-ex4s-n243-f6-e-s$s-d2; A5=$N/$LAB-ex4s-n243-f6-e-s$s-d5.mp4; [ -s $N/$a.mp4 ] && [ -s $A5 ] || continue
    [ -s $S/pairs/tail-T2-first-last-s$s-stock-left-arm-right.mp4 ] || pair $S/pairs/tail-T2-first-last-s$s-stock-left-arm-right.mp4 $A5 $N/$a.mp4 "first+last seed $s" "arm $nm"
    [ -s $S/pairs/tail-T2-flicker-view-first-last-s$s.mp4 ] || view $S/pairs/tail-T2-flicker-view-first-last-s$s.mp4 $E/$LAB-ex4s-n243-f6-e-s$s-d5-crf23.mp4 $E/$a-crf23.mp4 "first+last seed $s crf 23" "arm $nm"
    [ -s $S/sheets/tail-T2-first-last-s$s.jpg ] || $PY -I $P/t1762/sheet1762t.py $S/sheets/tail-T2-first-last-s$s.jpg $A5 $N/$a.mp4 "T2 $nm" >> $L 2>&1 || echo "$(now) FAILED sheet fl $s" >> $L
  done
else echo "$(now) pair/view functions not adapted: no pairs made" >> $L; fi
echo "$(now) POST1762F DONE" >> $L
