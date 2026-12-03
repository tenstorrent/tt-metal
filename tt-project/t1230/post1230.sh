#!/bin/bash
# READY1230POST
# post1230.sh <label> [nosend]: CPU only, after a blx04 job of task 1230. From the lossless frames in
# /home/smarton/fasth3/data/t1230/out/<label>: the served export of each clip (x264 veryfast crf 17, no sharpen), the
# chat-run tools' numbers against the start picture, RULE.txt (ii)'s figures, the same-noise pairs and still sheets under
# /home/smarton/fasth3/private/lcm-erosmax/, then the rows as a `ttp note` and a `ttp notify` starting 'LCM rows:'.
# Numbers only: the verdict words wait for the look at the stills. Run it as tt-project/harness/bin/fasth3-cpu bash post1230.sh <label>.
set -o pipefail
L=$1; SEND=${2:-send}
D=$(cd "$(dirname "$0")" && pwd); R=${T1230_POST_R:-/home/smarton/fasth3/data/t1230}; O=$R/out/$L
X=${T1230_POST_X:-/home/smarton/fasth3/private/lcm-erosmax}; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
PIC=/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/first.jpg
LASTPIC=/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/last.jpg
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
mkdir -p $X/clips $X/pairs $X/stills $X/rows/work
RAW="-f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24"
ENC="-an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv -r 24"
T="fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:x=6:y=6:fontsize=16:fontcolor=white:box=1:boxcolor=black@0.6"
case $L in v1t) M=ErosMax ;; v1tm025) M=Mystic ;; v1tref) M="ErosMax reference" ;; *) echo "bad label $L"; exit 2 ;; esac
clips=()
for j in $O/$L-ex4*.json; do
  [ -e "$j" ] || continue
  n=$(basename $j .json)
  [ -s $O/$n.yuv ] || { echo "$n: no frames"; continue; }
  if [ ! -s $X/clips/$n.mp4 ] || [ $O/$n.yuv -nt $X/clips/$n.mp4 ]; then
    ffmpeg -v error -y -threads 4 $RAW -i $O/$n.yuv $ENC $X/clips/$n.tmp.mp4 && mv $X/clips/$n.tmp.mp4 $X/clips/$n.mp4 || { echo "$n: export failed"; continue; }
  fi
  clips+=($X/clips/$n.mp4)
done
if [ ${#clips[@]} = 0 ]; then
  msg="task #1230 $L: no clip kept by the blx04 job ($(ls $O/*.error 2>/dev/null | wc -l) error files; $(tail -1 $O/setup.jsonl 2>/dev/null | cut -c1-300)) $(now)"
  echo "$msg"; [ $SEND = send ] && ttp note "$msg"
  exit 1
fi
cd $X/rows/work || exit 2
rm -f $X/rows/safe-$L.jsonl
$PY -I /home/smarton/chat-run/method.py $PIC $X/rows/method-$L.json "${clips[@]}" > $X/rows/method-$L.txt 2> $X/rows/method-$L.err
$PY -I /home/smarton/chat-run/dark.py $PIC "${clips[@]}" > $X/rows/dark-$L.txt 2> $X/rows/dark-$L.err
$PY -I /home/smarton/chat-run/first.py "${clips[@]}" > $X/rows/first-$L.txt 2> $X/rows/first-$L.err
for c in "${clips[@]}"; do
  case $c in *ex4fl-*) last=$LASTPIC ;; *) last=- ;; esac
  $PY -I $D/safe1230.py $X/rows/safe-$L.jsonl $c $PIC $last > /dev/null 2>> $X/rows/safe-$L.err
done
for e in $X/clips/$L-ex4*-eu-s44.mp4; do
  [ -e "$e" ] || continue
  l=${e/-eu-s44/-lcm-s44}; [ -e "$l" ] || continue
  t=$(basename $e .mp4); t=${t/-eu-s44/}; f=$(echo $t | sed -E 's/.*-f([0-9])$/\1/')
  case $t in *ex4fl-*) k="first+last"; fr=0,8,24,120,242; lp=$LASTPIC ;; *ex4r-*) k="reference"; fr=0,8,24,120; lp=- ;; *) k="start picture"; fr=0,8,24,120; lp=- ;; esac
  ffmpeg -v error -y -threads 4 -i $e -i $l -filter_complex "[0:v]scale=640:366,drawtext=$T:text='${M%% *} $f $k Euler %{n}'[a];[1:v]scale=640:366,drawtext=$T:text='${M%% *} $f $k LCM %{n}'[b];[a][b]hstack" $ENC $X/pairs/$t-euler-lcm.tmp.mp4 \
    && mv $X/pairs/$t-euler-lcm.tmp.mp4 $X/pairs/$t-euler-lcm.mp4 || echo "$t: pair failed"
  $PY -I $D/sheet1230.py $X/stills/$t-euler-lcm.png $PIC $fr $lp "Euler=$e" "LCM=$l" || echo "$t: sheet failed"
done
$PY -I $D/rows1230.py $L $O $X/rows/method-$L.json $X/rows/safe-$L.jsonl $X/rows/rows-$L.txt $X/rows/notify-$L.txt > /dev/null || { echo "rows failed"; exit 3; }
cat $X/rows/rows-$L.txt
[ $SEND = send ] || exit 0
head=$(sed -n '5,$p' $X/rows/rows-$L.txt | sed '/^$/,$d')
ttp note "task #1230 rows, $M, blx04 ($(now)). Frame 0 as rendered, no serving pin; served export (x264 veryfast crf 17, no sharpen) of the lossless frames; numbers only, the look at the stills comes next. arm | luma offset f0 f8 f24 f120 | gain | detail f0 f8 f24 f120 | flicker still; sign text; leaves
$head
Pairs: $X/pairs/, stills: $X/stills/, all rows and times: $X/rows/rows-$L.txt"
ttp notify --severity normal "LCM rows: $M on blx04, hedgehog ex4, seed 44, 10 s, 1344x768, the same start noise for each Euler and LCM pair. Frame 0 as rendered, no serving pin (do not read it against the as-served frame 0). Measured on the served export (x264 veryfast crf 17, no sharpen) of the lossless frames. Numbers only, I look at the stills next.
arm | luma offset f0 f8 f24 f120 | detail f0 f8 f24 f120 | flicker (still pixels)
$(cat $X/rows/notify-$L.txt)
Pairs (Euler left, LCM right): $X/pairs/  stills: $X/stills/  rows and times: $X/rows/rows-$L.txt"
ttp progress report result --key "rows-$L" "$M rows measured and sent: $X/rows/rows-$L.txt" || true
