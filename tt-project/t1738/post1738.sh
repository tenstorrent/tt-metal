#!/bin/bash
KEY=${T1738_KEY:-pair}  # the chain key: names the tasks file, the label and the records folder
# post1738.sh: after the pair chain of task 1738 (CPU only, the project host). Run as
#   tt-project/harness/bin/fasth3-cpu tt-project/t1738/post1738.sh
# 1) the measures of task 1713's rule lines 3 to 6 (the five commands of tt-project/t1713/measure1713w.sh, unchanged)
#    for base b (as served: 79872 without the floor) against head n (79872 with the floor), seeds 44 42 43;
# 2) the sound of each clip on its own (tt-project/t1713/audio1713k.py); 3) ROWS-pair.md by judge1738.py;
# 4) the sheet: per seed pair (base left, head right, labelled), |head - base| x8 and a page with both frame-to-frame
#    difference videos (the recipe of tt-project/t1713/pairs1713.sh), an index page and the rows file.
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; H=$P/t1738
D=/home/smarton/fasth3/data/flash-floor-79872; F=$D/out/$KEY; T=$D/tools; O=$D/measures.jsonl; A=$D/audio.jsonl
L=/home/smarton/fasth3/private/flash-floor-79872
PY=$R/python_env/bin/python
PIC=/home/smarton/fasth3/data/t1444/frames/ex4-first.png; LAST=/home/smarton/fasth3/data/t1444/frames/ex4-last.png
mkdir -p $T "$L/pairs" "$L/tmp/w"
for f in h3_clip_measures.py h3_bg_stability.py; do
  git -C $R show origin/ltx-rt:models/tt_dit/tests/models/ltx/tools/$f > $T/$f.tmp && mv $T/$f.tmp $T/$f || { echo "post: no $f"; exit 3; }
done
clip() { echo $F/t1738-$KEY-$1ex4s-n243-f6-e-s$2.mp4; }
for s in 44 42 43; do
  a=$(clip b $s); b=$(clip n $s)
  [ -s $a ] && [ -s $b ] || { echo "post: clip missing, seed $s"; continue; }
  grep -q "\"PAIR\": \"b:n s$s\"" $O 2> /dev/null && continue
  $PY $T/h3_clip_measures.py first_frames $a $b --pic $PIC >> $O 2>> $D/measures.err
  $PY $T/h3_clip_measures.py picture_offsets $a $b --pic $PIC >> $O 2>> $D/measures.err
  $PY $T/h3_clip_measures.py still_flicker $a $b >> $O 2>> $D/measures.err
  $PY $T/h3_bg_stability.py --pair $a $b >> $O 2>> $D/measures.err
  $PY $P/t1713/last1713f.py $LAST $a $b >> $O 2>> $D/measures.err
  echo "{\"PAIR\": \"b:n s$s\", \"as_served\": \"$a\", \"arm\": \"$b\"}" >> $O
  echo "post: measures seed $s done"
done
: > $A.tmp
for s in 44 42 43; do for x in b n; do
  c=$(clip $x $s); [ -s $c ] && $PY -I $P/t1713/audio1713k.py $c >> $A.tmp 2>> $D/measures.err
done; done
mv $A.tmp $A
$PY -I $H/judge1738.py $F $O t1738-$KEY > $D/ROWS-pair.md.tmp 2> $D/judge.err && mv $D/ROWS-pair.md.tmp $D/ROWS-pair.md
echo "post: judge rc=$? ($(grep -c '^VERDICT' $D/ROWS-pair.md 2> /dev/null) verdict lines)"
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
X8='lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'
DIFF="scale=640:-2:flags=area,format=gbrp,tblend=all_mode=difference,$X8"
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
txt="fontfile=$FONT:x=24:y=24:fontsize=40:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=10"
fail=0
fo() { # fo <out> <ffmpeg args with @TMP@>
  local o=$1 tmp a; local -a cmd=(); shift
  [ -s "$o" ] && return 0
  tmp=$L/tmp/w/$(basename "$o"); rm -f "$tmp"
  for a in "$@"; do cmd+=("${a//@TMP@/$tmp}"); done
  "${cmd[@]}" </dev/null && [ -s "$tmp" ] && mv "$tmp" "$o" && { echo "ok $(basename "$o")"; return 0; }
  rm -f "$tmp"; echo "FAILED $(basename "$o")"; fail=1; return 1
}
{ echo '<!doctype html><meta charset="utf-8"><title>Flash first+last at padded 79872: base against head</title>'
  echo '<body style="font-family:sans-serif;max-width:1300px"><h2>Flash first+last, 10 s 1344x768, served-length prompt (padded 79872)</h2>'
  echo '<p>Left: base (79872 as served, slow table entry). Right: head (79872 with the fast entry). Same noise, one job, one model load. Rows: <a href="ROWS-pair.md">ROWS-pair.md</a></p>'; } > $L/index.html.tmp
for s in 44 42 43; do
  b=$(clip b $s); a=$(clip n $s); k=s$s
  [ -s "$b" ] && [ -s "$a" ] || { echo "MISSING $k"; fail=1; continue; }
  fo "$L/pairs/pair-$k.mp4" ffmpeg -v error -y -threads 4 -i "$b" -i "$a" -filter_complex \
    "[0:v]drawtext=text='base (79872 as served)':$txt[a];[1:v]drawtext=text='head (79872 fast entry)':$txt[b];[a][b]hstack=inputs=2,scale=1280:-2" $X264 -an @TMP@
  fo "$L/pairs/absdiff-$k.mp4" ffmpeg -v error -y -threads 4 -i "$a" -i "$b" -filter_complex \
    "[0:v]format=gbrp[a];[1:v]format=gbrp[b];[a][b]blend=all_mode=difference,$X8" $X264 -an @TMP@
  fo "$L/tmp/d-base-$k.mp4" ffmpeg -v error -y -threads 4 -i "$b" -vf "$DIFF" $X264 -an @TMP@
  fo "$L/tmp/d-head-$k.mp4" ffmpeg -v error -y -threads 4 -i "$a" -vf "$DIFF" $X264 -an @TMP@
  [ -s "$L/pairs/pair-$k.mp4" ] && [ -s "$L/tmp/d-base-$k.mp4" ] && [ -s "$L/tmp/d-head-$k.mp4" ] && \
    fo "$L/pairs/page-$k.mp4" ffmpeg -v error -y -threads 4 -i "$L/pairs/pair-$k.mp4" -i "$L/tmp/d-base-$k.mp4" \
      -i "$L/tmp/d-head-$k.mp4" -filter_complex "[1:v][2:v]hstack=inputs=2,scale=1280:-2[x];[0:v][x]vstack=inputs=2" $X264 -an @TMP@
  cp -f "$b" "$L/pairs/base-$k.mp4"; cp -f "$a" "$L/pairs/head-$k.mp4"
  { echo "<h3>seed $s</h3><video src=\"pairs/pair-$k.mp4\" controls loop muted width=\"1280\"></video>"
    echo "<p>|head - base| x8: <a href=\"pairs/absdiff-$k.mp4\">absdiff-$k.mp4</a>; pair over the frame-to-frame differences x8 (base left, head right): <a href=\"pairs/page-$k.mp4\">page-$k.mp4</a>; with sound: <a href=\"pairs/base-$k.mp4\">base</a>, <a href=\"pairs/head-$k.mp4\">head</a></p>"; } >> $L/index.html.tmp
done
echo '</body>' >> $L/index.html.tmp; mv $L/index.html.tmp $L/index.html
cp -f $D/ROWS-pair.md $L/ 2> /dev/null
[ $fail = 0 ] && rm -rf "$L/tmp"
echo "POST1738_END fail=$fail pairs=$(ls "$L/pairs" | wc -l) measures=$(grep -c PAIR $O 2> /dev/null)"
exit $fail
