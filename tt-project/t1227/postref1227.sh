#!/bin/bash
# postref1227.sh [<anchored|plain> ...]: measure and show the CPU reference runs of ref1227.sh that are done (448x256,
# 124 frames, seed 44), CPU only, seconds each. For each: the lossless frames as yuv420p, mean luma and spread per frame
# of them and of the export (luma1227.py, RULE.txt) -> meas/ref.jsonl; stills of frames 0, 8, 27, 54, 82, 104, 123 ->
# look/strip-ref-<arm>.png; the first picture, frame 0 and their difference x 4 (the last picture and frame 123 too) ->
# look/{first,last}-ref-<arm>.png and meas/ref-first.jsonl; the clip over its change from the frame before x 8 ->
# clips/col-ref-<arm>.mp4; then the page (page1227.py). ref1227.sh runs it after its own arm, inside its fasth3-cpu place.
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=${T1227_POST_R:-/home/smarton/fasth3/data/t1227}; X=${T1227_POST_X:-/home/smarton/fasth3/private/lx-ref-dark}
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; F=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
S=448x256; LASTF=123
RAW="-f rawvideo -pix_fmt yuv420p -s $S -r 24"
ENC="-an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv -r 24"
T="fontfile=$F:x=6:y=6:fontsize=12:fontcolor=white:box=1:boxcolor=black@0.6"
mkdir -p $X/clips $X/meas $X/look
[ $# -gt 0 ] || set -- anchored plain
for w in "$@"; do
  O=$R/ref/ex4-$w-s44; n=ref-$w
  [ -e $O/DONE ] && [ -s $O/$w.mp4 ] || { echo "postref1227: $w is not done"; continue; }
  [ "$(ls $O/frames/*.png | wc -l)" = $((LASTF + 1)) ] || { echo "postref1227: $w has $(ls $O/frames/*.png | wc -l) frames, not $((LASTF + 1))"; continue; }
  [ -s $O/lossless.yuv ] || { ffmpeg -v error -y -threads 2 -start_number 0 -i $O/frames/%04d.png -f rawvideo -pix_fmt yuv420p $O/lossless.tmp.yuv \
    || ffmpeg -v error -y -threads 2 -pattern_type glob -i "$O/frames/*.png" -f rawvideo -pix_fmt yuv420p $O/lossless.tmp.yuv; mv $O/lossless.tmp.yuv $O/lossless.yuv; }
  cp $O/$w.mp4 $X/clips/$n-s44.tmp.mp4 && mv $X/clips/$n-s44.tmp.mp4 $X/clips/$n-s44.mp4
  rm -f $X/meas/$n.jsonl.tmp $X/meas/$n-first.jsonl.tmp
  T1227_SIZE=$S $PY -I $D/luma1227.py $X/meas/$n.jsonl.tmp $O/lossless.yuv $X/clips/$n-s44.mp4 && mv $X/meas/$n.jsonl.tmp $X/meas/$n.jsonl
  T1227_SIZE=$S $PY -I $D/first1227.py $X/meas/$n-first.jsonl.tmp $n $O/lossless.yuv $R/ref/ex4-first-448x256.png $R/ref/ex4-last-448x256.png \
    && mv $X/meas/$n-first.jsonl.tmp $X/meas/$n-first.jsonl
  ffmpeg -v error -y -threads 2 $RAW -i $O/lossless.yuv -vf \
"select='eq(n,0)+eq(n,8)+eq(n,27)+eq(n,54)+eq(n,82)+eq(n,104)+eq(n,$LASTF)',scale=336:192,drawtext=$T:text='$n',tile=7x1" \
    -frames:v 1 -update 1 $X/look/strip-$n.png
  for e in first:0 last:$LASTF; do
    k=${e%:*}; f=${e#*:}
    ffmpeg -v error -y -threads 2 -i $R/ref/ex4-$k-448x256.png $RAW -i $O/lossless.yuv -filter_complex \
"[0:v]format=yuv420p,split[p0][p1];[1:v]select='eq(n,$f)',split[f0][f1];\
[p1][f1]blend=all_mode=difference,lutyuv=y='clip(val*4,0,255)':u=128:v=128,drawtext=$T:text='difference x 4'[d];\
[p0]drawtext=$T:text='ex4 $k picture'[p];[f0]drawtext=$T:text='$n frame $f'[q];[p][q][d]hstack=inputs=3" \
      -frames:v 1 -update 1 $X/look/$k-$n.png
  done
  ffmpeg -v error -y -threads 2 -i $X/clips/$n-s44.mp4 -filter_complex \
"[0:v]split[a0][a1];[a0]scale=640:366,drawtext=$T:text='$n  %{n}'[a];\
[a1]format=gray,tblend=all_mode=difference,lutyuv=y='clip(val*8,0,255)',scale=640:366,format=yuv420p,drawtext=$T:text='change from the frame before x 8  %{eif\:n+1\:d}'[c];\
[a][c]vstack" $ENC $X/clips/col-$n.tmp.mp4 && mv $X/clips/col-$n.tmp.mp4 $X/clips/col-$n.mp4
  echo "postref1227 $w: $($PY -I -c "
import json,sys
r=[json.loads(l) for l in open(sys.argv[1])][0]
print('y0', r['y0'], 'lowest', r['y_min'], 'at', r['at'], 'ratio', r['min_over_y0'], 'under 0.85:', r['under_0.85'], r['runs_0.85'], 'dark' if r['dark'] else 'not dark')" $X/meas/$n.jsonl)"
done
$PY -I $D/page1227.py $X && echo "postref1227 page: $X/index.html"
