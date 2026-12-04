#!/bin/bash
# rowsA1288.sh: job A's level rows into NOTES.md and the 'size:' note, CPU only, run by chain1288.sh right after job A.
# Run: tt-project/harness/bin/fasth3-cpu bash rowsA1288.sh
# For each kept clip of job A: the served encode from its lossless yuv420p frames (x264 veryfast crf 17, 24 fps, no
# filter, no sharpen), then rows1288.py (RULE-SIZE.txt (i)). Writes only under /home/smarton/fasth3/data/t1288/out/cmp
# and NOTES.md. No time figure is read or written.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1288; O=/home/smarton/fasth3/data/t1288/out; X=$O/cmp
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
ENC="-an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv -r 24"
mkdir -p $X; T=$X/rowsA.txt; : > $T
for c in a:ap-d:1344:768:191987712 b:mp-d:1152:640:174735360; do
  IFS=: read -r arm tok w h bytes <<< "$c"
  y=$O/lxa/lxa-$tok-s44.yuv; j=$O/lxa/lxa-$tok-s44.json; m=$X/$arm-crf17.mp4
  if [ ! -s $j ] || [ "$(stat -c %s $y 2>/dev/null)" != $bytes ]; then
    echo "- clip ($arm) ($tok): no clip kept by job A ($(head -c 200 $O/lxa/stopped 2>/dev/null | tr '\n' ' '))" >> $T; continue
  fi
  if [ ! -s $m ]; then
    ffmpeg -v error -y -threads 4 -f rawvideo -pix_fmt yuv420p -s ${w}x$h -r 24 -i $y $ENC $X/$arm-crf17.tmp.mp4 && mv $X/$arm-crf17.tmp.mp4 $m \
      || { echo "- clip ($arm) ($tok): the export failed" >> $T; continue; }
  fi
  $PY -I $D/rows1288.py clip "clip ($arm)" $j $m $w $h >> $T 2>> $X/rowsA.err || echo "- clip ($arm) ($tok): the measure failed (see $X/rowsA.err)" >> $T
done
S=
if [ -s $X/a-crf17.rows.json ] && [ -s $X/b-crf17.rows.json ]; then
  S=$($PY -I $D/rows1288.py pair $X/a-crf17.rows.json $X/b-crf17.rows.json 2>> $X/rowsA.err) || S=
fi
[ -n "$S" ] || S="size: the pair is not whole: $(cut -c1-330 $T | head -n 2 | tr '\n' ' ')"
echo "$S" > $X/size-line.txt
{
  printf '\n## Job A rows (rowsA1288.sh, %s)\n\n' "$(TZ=America/Los_Angeles date '+%Y-%m-%d %H:%M PST')"
  echo "Measure of RULE-SIZE.txt (i) (crf 17 export decoded back). Beside them: full size x 158 (job 477) 75.7/80.4/79.1/79.2/79.1, mean of five 78.7; 896x512 x 158 (job 533) 118.8; the pictures 125.05."
  cat $T
  echo
  echo "$S"
} >> $D/NOTES.md
cut -c1-500 $T
ttp note "$(printf '%s' "$S" | cut -c1-900)" > /dev/null 2>&1 || echo "ROWSA1288: the size note failed (the line is in NOTES.md and $X/size-line.txt)"
$P/harness/bin/tp-commit "tt-project: t1288 job A's level rows in the notes

Co-Authored-By: Claude <noreply@anthropic.com>" tt-project/t1288/NOTES.md > /dev/null 2>&1 || echo "ROWSA1288: the notes commit failed (rows are in NOTES.md)"
ttp progress report result --key t1288-jobA "$(printf '%s' "$S" | cut -c1-300)" > /dev/null 2>&1 || true
echo "ROWSA1288: done"
