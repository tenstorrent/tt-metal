#!/bin/bash
# post1762g.sh: CPU reads of the nine clips of arm T3 (forward 1 dense, 2-3 sparse, 4-6 dense, tau 1.25) of task 1762
# (message id 5386; label t1762dg-served, job t1762dg1-185436: T3 = -d3, with its T2 = -d2 and all-dense = -d5 twins).
# Run as: tt-project/harness/bin/fasth3-cpu bash tt-project/t1762/post1762g.sh   (one process at a time; resumes).
# Same reads and order as post1762f.sh: crf 23 re-encodes -> text still-area flicker (t1700/flicker1634c.py, stock of the
# same seed as base) -> first+last windows and brightness row (chat-run/first.py) -> READ-DONE -> background
# (t990/bgstab.py) -> BG-DONE -> pairs, flicker views and frame sheets -> POST1762G DONE.
# Stock: text = the record's stock clip (t1762fl-served; byte-identical to this job's -d5), first+last = this job's -d5.
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; PY=$R/python_env/bin/python
S=/home/smarton/fasth3/private/flash-still; D=/home/smarton/fasth3/data/flash-still; O=$D/out; E=$D/enc23
LAB=t1762dg-served; N=$O/$LAB; W=$S/rows/dg; L=$W/post.log; PIC=/home/smarton/fasth3/data/t1444/frames/ex4-first.png
F=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
X264="-c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
mkdir -p $W $E $S/pairs $S/sheets; now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
echo "$(now) post1762g starts" >> $L
for f in $N/$LAB-st[123]s-n243-f6-t-s4[23]-d3.mp4 $N/$LAB-ex4s-n243-f6-e-s4[234]-d[35].mp4; do
  [ -s "$f" ] || continue; b=$(basename "$f" .mp4); [ -s "$E/$b-crf23.mp4" ] && continue
  ffmpeg -nostdin -v error -y -threads 4 -i "$f" $X264 -an "$E/$b-crf23.tmp.mp4" && mv "$E/$b-crf23.tmp.mp4" "$E/$b-crf23.mp4" || echo "$(now) FAILED encode $b" >> $L
done
echo "$(now) encodes: $(ls $E | grep -c "^$LAB-") ours" >> $L
for f in $N/$LAB-st[123]s-n243-f6-t-s4[23]-d3.mp4; do
  [ -s "$f" ] || continue; b=$(basename "$f" .mp4); tok=${b#$LAB-}; s=$(echo "$tok" | sed -n 's/.*-s\(4[0-9]\).*/\1/p'); c=${tok%%s-*}
  st=t1762fl-served-${c}s-n243-f6-t-s$s
  [ -s $W/flicker-$tok-crf23.json ] || $PY -I $P/t1700/flicker1634c.py $P/t1538 $W/flicker-$tok-crf23.json $E/$st-crf23.mp4 $E/$b-crf23.mp4 >> $L 2>&1 < /dev/null
  [ -s $W/flicker-$tok-export.json ] || $PY -I $P/t1700/flicker1634c.py $P/t1538 $W/flicker-$tok-export.json $O/t1762fl-served/$st.mp4 $f >> $L 2>&1 < /dev/null
  echo "$(now) flicker $tok done" >> $L
done
for f in $N/$LAB-ex4s-n243-f6-e-s4[234]-d[35].mp4; do
  [ -s "$f" ] || continue; b=$(basename "$f" .mp4); tok=${b#$LAB-}
  [ -s $W/first-$tok-crf23.txt ] || { $PY -I /home/smarton/chat-run/first.py $PIC $E/$b-crf23.mp4 > $W/first-$tok-crf23.tmp 2>> $L < /dev/null && mv $W/first-$tok-crf23.tmp $W/first-$tok-crf23.txt; }
  [ -s $W/first-$tok-export.txt ] || { $PY -I /home/smarton/chat-run/first.py $PIC $f > $W/first-$tok-export.tmp 2>> $L < /dev/null && mv $W/first-$tok-export.tmp $W/first-$tok-export.txt; }
  echo "$(now) first $tok done" >> $L
done
echo "$(now) READ-DONE" >> $L
: > $W/bg.pairs
for f in $N/$LAB-st[123]s-n243-f6-t-s4[23]-d3.mp4; do
  [ -s "$f" ] || continue; tok=$(basename "$f" .mp4); tok=${tok#$LAB-}; s=$(echo "$tok" | sed -n 's/.*-s\(4[0-9]\).*/\1/p'); c=${tok%%s-*}
  echo "$tok $O/t1762fl-served/t1762fl-served-${c}s-n243-f6-t-s$s.mp4 $f" >> $W/bg.pairs
done
for s in 42 43 44; do
  [ -s $N/$LAB-ex4s-n243-f6-e-s$s-d5.mp4 ] && [ -s $N/$LAB-ex4s-n243-f6-e-s$s-d3.mp4 ] && echo "ex4s-n243-f6-e-s$s-d3 $N/$LAB-ex4s-n243-f6-e-s$s-d5.mp4 $N/$LAB-ex4s-n243-f6-e-s$s-d3.mp4" >> $W/bg.pairs
done
if [ ! -s $W/bg.jsonl ] || [ "$(wc -l < $W/bg.jsonl)" != "$(wc -l < $W/bg.pairs)" ]; then
  $PY -I $P/t990/bgstab.py --pairs $W/bg.pairs --out $W/bg.tmp --viz $D/bgviz > $W/bg.log 2>&1 < /dev/null && mv $W/bg.tmp $W/bg.jsonl
fi
echo "$(now) BG-DONE rc $? rows $(wc -l < $W/bg.jsonl 2>/dev/null)" >> $L
sed -n '/^pair() {/,/^}/p' $S/scripts/post-text.sh | sed 's/arm 1 dense + 5 sparse tau 1.25 \$4/$5 $4/' > $W/pair.inc
sed -n '/^view() {/,/^}/p' $S/scripts/flickview.sh | sed 's/arm 1 dense + 5 sparse \$4/$5 $4/' > $W/view.inc
T="fontfile=$F:x=24:y=24:fontsize=44:fontcolor=white:box=1:boxcolor=black@0.6"
nm="sparse on 2-3"
if [ "$(grep -c '\$5 \$4' $W/pair.inc)" = 1 ] && [ "$(grep -c '\$5 \$4' $W/view.inc)" = 1 ]; then
  . $W/pair.inc; . $W/view.inc
  for c in st1 st2 st3; do for s in 42 43; do
    st=t1762fl-served-${c}s-n243-f6-t-s$s; a=$LAB-${c}s-n243-f6-t-s$s-d3
    [ -s $N/$a.mp4 ] || continue
    [ -s $S/pairs/tail-T3-text-$c-s$s-stock-left-arm-right.mp4 ] || pair $S/pairs/tail-T3-text-$c-s$s-stock-left-arm-right.mp4 $O/t1762fl-served/$st.mp4 $N/$a.mp4 "text $c seed $s" "arm $nm"
    [ -s $S/pairs/tail-T3-flicker-view-text-$c-s$s.mp4 ] || view $S/pairs/tail-T3-flicker-view-text-$c-s$s.mp4 $E/$st-crf23.mp4 $E/$a-crf23.mp4 "text $c seed $s crf 23" "arm $nm"
    [ -s $S/sheets/tail-T3-text-$c-s$s.jpg ] || $PY -I $P/t1762/sheet1762t.py $S/sheets/tail-T3-text-$c-s$s.jpg $O/t1762fl-served/$st.mp4 $N/$a.mp4 "T3 $nm" >> $L 2>&1 || echo "$(now) FAILED sheet $c $s" >> $L
  done; done
  for s in 42 43 44; do
    a=$LAB-ex4s-n243-f6-e-s$s-d3; A5=$N/$LAB-ex4s-n243-f6-e-s$s-d5.mp4; [ -s $N/$a.mp4 ] && [ -s $A5 ] || continue
    [ -s $S/pairs/tail-T3-first-last-s$s-stock-left-arm-right.mp4 ] || pair $S/pairs/tail-T3-first-last-s$s-stock-left-arm-right.mp4 $A5 $N/$a.mp4 "first+last seed $s" "arm $nm"
    [ -s $S/pairs/tail-T3-flicker-view-first-last-s$s.mp4 ] || view $S/pairs/tail-T3-flicker-view-first-last-s$s.mp4 $E/$LAB-ex4s-n243-f6-e-s$s-d5-crf23.mp4 $E/$a-crf23.mp4 "first+last seed $s crf 23" "arm $nm"
    [ -s $S/sheets/tail-T3-first-last-s$s.jpg ] || $PY -I $P/t1762/sheet1762t.py $S/sheets/tail-T3-first-last-s$s.jpg $A5 $N/$a.mp4 "T3 $nm" >> $L 2>&1 || echo "$(now) FAILED sheet fl $s" >> $L
  done
else echo "$(now) pair/view functions not adapted: no pairs made" >> $L; fi
echo "$(now) POST1762G DONE" >> $L
