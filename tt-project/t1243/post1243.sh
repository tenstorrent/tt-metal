#!/bin/bash
# READY1243POST
# post1243.sh: CPU only, after the blx04 jobs of task #1243. From the lossless frames in /home/smarton/fasth3/data/t1243/out/dl0
# (MINIMAX_H3_DYNAMIC_LENGTH=0) and out/dl1 (=1): the served export of each clip (x264 veryfast crf 17, no sharpen), the
# frames' sha256, the chat-run tools' numbers (first.py, dark.py, method.py; read only, python -I) on these exports and on
# the three existing value-0 clips (task #1230's two and blx04 job 155's), one same-noise pair per forwards count (the
# value 0 left, the value 1 right, each colour video with its difference video under it), a sign-text crop pair, the
# stills and strips of look1243.py, and the table (rows1243.py). Output: /home/smarton/fasth3/private/erosmax-dynlen/.
# Numbers only: the verdict words wait for the look at the stills (RULE-DL.txt). No frames are deleted here.
# Run it as tt-project/harness/bin/fasth3-cpu bash post1243.sh. A rerun redoes the measures and keeps finished exports.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1243
X=/home/smarton/fasth3/private/erosmax-dynlen; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
PIC=/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/first.jpg
OLD="/home/smarton/fasth3/private/lcm-erosmax/clips/v1t-ex4s-10-f6-eu-s44.mp4 /home/smarton/fasth3/private/lcm-erosmax/clips/v1t-ex4s-10-f4-eu-s44.mp4 /home/smarton/fasth3/private/turbo-sampler/clips/v1t-ex4i-10-f6-t-s44.mp4"
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
mkdir -p $X/clips $X/pairs $X/rows/work
cp $D/RULE-DL.txt $X/RULE-DL.txt
RAW="-f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24"
ENC="-an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv -r 24"
T="fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:x=6:y=6:fontsize=16:fontcolor=white:box=1:boxcolor=black@0.6"
FRAME=$((1344 * 768 * 3 / 2))
clips=()
for lab in dl0 dl1; do
  for j in $R/out/$lab/$lab-ex4s-*.json; do
    [ -e "$j" ] || continue
    n=$(basename $j .json); y=$R/out/$lab/$n.yuv
    if [ -s $y ]; then
      [ "$(stat -c %s $y)" = $((243 * FRAME)) ] || { echo "$n: frames file is $(stat -c %s $y) bytes, not 243 frames: left out"; continue; }
      grep -q " $y\$" $X/rows/sha.txt 2>/dev/null || sha256sum $y >> $X/rows/sha.txt
      if [ ! -s $X/clips/$n.mp4 ] || [ $y -nt $X/clips/$n.mp4 ]; then
        ffmpeg -v error -y -threads 4 $RAW -i $y $ENC $X/clips/$n.tmp.mp4 && mv $X/clips/$n.tmp.mp4 $X/clips/$n.mp4 || { echo "$n: export failed"; continue; }
      fi
    fi
    [ -s $X/clips/$n.mp4 ] && clips+=($X/clips/$n.mp4) || echo "$n: no frames and no export"
  done
done
echo "post1243 $(now): ${#clips[@]} clips: ${clips[*]##*/}"
if [ ${#clips[@]} = 0 ]; then
  ttp progress report result --key post1243 "task #1243: no clip kept by the blx04 jobs ($(now)): $(cat $D/all1243.done 2>/dev/null)" || true
  exit 1
fi
cd $X/rows/work || exit 2
for o in $OLD; do [ -s $o ] && clips+=($o) || echo "existing clip missing: $o"; done
$PY -I /home/smarton/chat-run/first.py "${clips[@]}" > $X/rows/first.txt 2> $X/rows/first.err || echo "first.py failed: $(tail -2 $X/rows/first.err)"
$PY -I /home/smarton/chat-run/method.py $PIC $X/rows/method.json "${clips[@]}" > $X/rows/method.txt 2> $X/rows/method.err || echo "method.py failed: $(tail -2 $X/rows/method.err)"
$PY -I /home/smarton/chat-run/dark.py $PIC "${clips[@]}" > $X/rows/dark.txt 2> $X/rows/dark.err || echo "dark.py failed: $(tail -2 $X/rows/dark.err)"
DIFF="format=gray,tblend=all_mode=difference,lut=y=val*8,format=yuv420p"
for f in 6 4; do
  a=$X/clips/dl0-ex4s-10-f$f-eu-s44.mp4; b=$X/clips/dl1-ex4s-10-f$f-eu-s44.mp4
  [ -s $a ] && [ -s $b ] || { echo "$f forwards: an arm is missing, no pair"; continue; }
  ffmpeg -v error -y -threads 4 -i $a -i $b -filter_complex "[0:v]split[a0][a1];[1:v]split[b0][b1];\
[a0]scale=640:366,drawtext=$T:text='ErosMax $f forwards DYNAMIC_LENGTH 0 as serving %{n}'[ca];\
[b0]scale=640:366,drawtext=$T:text='ErosMax $f forwards DYNAMIC_LENGTH 1 as main %{n}'[cb];\
[a1]$DIFF,scale=640:366,drawtext=$T:text='value 0 change from the frame before x8'[da];\
[b1]$DIFF,scale=640:366,drawtext=$T:text='value 1 change from the frame before x8'[db];\
[ca][cb]hstack[top];[da][db]hstack[bot];[top][bot]vstack" $ENC $X/pairs/f$f-dl0-dl1.tmp.mp4 \
    && mv $X/pairs/f$f-dl0-dl1.tmp.mp4 $X/pairs/f$f-dl0-dl1.mp4 || echo "$f forwards: pair failed"
  C="crop=384:256:960:268"
  ffmpeg -v error -y -threads 4 -i $a -i $b -filter_complex "[0:v]$C,split[a0][a1];[1:v]$C,split[b0][b1];\
[a0]scale=768:512:flags=neighbor,drawtext=$T:text='sign text $f forwards value 0 %{n}'[ca];\
[b0]scale=768:512:flags=neighbor,drawtext=$T:text='sign text $f forwards value 1 %{n}'[cb];\
[a1]$DIFF,scale=768:512:flags=neighbor,drawtext=$T:text='value 0 change x8'[da];\
[b1]$DIFF,scale=768:512:flags=neighbor,drawtext=$T:text='value 1 change x8'[db];\
[ca][cb]hstack[top];[da][db]hstack[bot];[top][bot]vstack" $ENC $X/pairs/f$f-sign-dl0-dl1.tmp.mp4 \
    && mv $X/pairs/f$f-sign-dl0-dl1.tmp.mp4 $X/pairs/f$f-sign-dl0-dl1.mp4 || echo "$f forwards: sign crop pair failed"
  $PY -I $D/look1243.py $f $a $b $X/pairs $X/rows > /dev/null 2> $X/rows/look-f$f.err || echo "$f forwards: look failed: $(tail -2 $X/rows/look-f$f.err)"
done
$PY -I $D/rows1243.py $R $X/rows $X/TABLE-DL.txt > /dev/null 2> $X/rows/rows.err || { echo "rows failed: $(tail -3 $X/rows/rows.err)"; exit 3; }
sed -n '/^B\./,/^C\./p' $X/TABLE-DL.txt | cut -c1-700
ttp progress report result --key post1243 "task #1243 rows written $(now): $X/TABLE-DL.txt, ${#clips[@]} clips measured, pairs $(ls $X/pairs/*.mp4 2>/dev/null | wc -l); numbers only, the look at the stills comes next" || true
