#!/bin/bash
# rowsA1275.sh: job A's level rows into NOTES.md, CPU only, run by chain1275.sh after job A and before job B is
# submitted ("Job B, after job A's rows are in notes"). Run: tt-project/harness/bin/fasth3-cpu bash rowsA1275.sh
# For each kept clip of job A: the served encode from its lossless yuv420p frames (x264 veryfast crf 17, 24 fps, no
# filter, no sharpen), then rows1275.py. Writes only under /home/smarton/fasth3/data/t1275/out/cmp and NOTES.md.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1275; O=/home/smarton/fasth3/data/t1275/out; X=$O/cmp
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
ENC="-an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv -r 24"
mkdir -p $X; T=$X/rowsA.txt; : > $T
for c in S:s6-d:1344:768:244629504 H:hp-d:896:512:108724224; do
  IFS=: read -r arm tok w h bytes <<< "$c"
  y=$O/lxa/lxa-$tok-s44.yuv; j=$O/lxa/lxa-$tok-s44.json; m=$X/$arm-crf17.mp4
  if [ ! -s $j ] || [ "$(stat -c %s $y 2>/dev/null)" != $bytes ]; then
    echo "- arm $arm ($tok): no clip kept by job A ($(head -c 200 $O/lxa/stopped 2>/dev/null | tr '\n' ' '))" >> $T; continue
  fi
  if [ ! -s $m ]; then
    ffmpeg -v error -y -threads 4 -f rawvideo -pix_fmt yuv420p -s ${w}x$h -r 24 -i $y $ENC $X/$arm-crf17.tmp.mp4 && mv $X/$arm-crf17.tmp.mp4 $m \
      || { echo "- arm $arm ($tok): the export failed" >> $T; continue; }
  fi
  $PY -I $D/rows1275.py "arm $arm" $j $m $w $h >> $T 2>> $X/rowsA.err || echo "- arm $arm ($tok): the measure failed (see $X/rowsA.err)" >> $T
done
{
  printf '\n## Job A rows (rowsA1275.sh, %s)\n\n' "$(TZ=America/Los_Angeles date '+%Y-%m-%d %H:%M PST')"
  echo "Measure of RULE.txt (crf 17 export decoded back). Beside them: our shift (job 477) 75.7/80.4/79.1/79.2/79.1, clip mean 79.2; the pictures 125.05; 448x256 gives 113-116."
  cat $T
} >> $D/NOTES.md
cat $T | cut -c1-400
$P/harness/bin/tp-commit "tt-project: t1275 job A's level rows in the notes

Co-Authored-By: Claude <noreply@anthropic.com>" tt-project/t1275/NOTES.md > /dev/null 2>&1 || echo "ROWSA1275: the notes commit failed (rows are in NOTES.md)"
$P/harness/bin/ttp progress report --key jobA result "task 1275 job A level rows: $(cut -c1-330 $T | head -n 2 | tr "\n" " ")" > /dev/null 2>&1 || true
echo "ROWSA1275: done"
