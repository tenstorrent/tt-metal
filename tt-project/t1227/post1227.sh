#!/bin/bash
# post1227.sh: the CPU steps after task #1227's device job, on the clips out/lxd holds (a clip = its record and its
# lossless 1344x768 yuv420p frames). Run: tt-project/harness/bin/fasth3-cpu bash post1227.sh
#  1. the served encode of each clip (sulphur ltx_server/h3.py X264_ARGS: x264 veryfast crf 17, 24 fps, no filter, no
#     sharpen, no sound) -> clips/<name>.mp4
#  2. mean luma and luma spread per frame of the lossless frames and of that export (luma1227.py) -> meas/lxd.jsonl
#  3. a playable pair of each arm against the control (a-d, job 411's request again; job 411's own export when a-d is
#     not kept), the change from the frame before x 8 under each -> clips/pair-<token>.mp4
#  4. stills: frames 0, 10, 35, 69, 105, 133, 157 of each clip in a row -> look/strip-<token>.png; the first anchored
#     picture, frame 0 and their difference x 4 -> look/first-<token>.png (the same for the last picture and frame 157)
#  5. frame 0 against the first picture and frame 157 against the last, as numbers (first1227.py) -> meas/first.jsonl
# Nothing here times anything. Reruns redo only what is missing; the measures are rewritten whole.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1227; O=${T1227_POST_O:-$R/out/lxd}; X=${T1227_POST_X:-/home/smarton/fasth3/private/lx-ref-dark}
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; F=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
RAW="-f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24"
ENC="-an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv -r 24"
T="fontfile=$F:x=6:y=6:fontsize=16:fontcolor=white:box=1:boxcolor=black@0.6"
mkdir -p $X/clips $X/meas $X/look
names=
for y in $O/lxd-*-s44.yuv; do
  n=$(basename "$y" .yuv); [ -s $O/$n.json ] || continue
  case $n in lxd-sa-d-s44 | lxd-sl-d-s44 | lxd-ha-d-s44 | lxd-f22a-d-s44) continue ;; esac  # another size or length: postsz1227.sh
  names="$names $n"
  [ -s $X/clips/$n.mp4 ] || { ffmpeg -v error -y -threads 4 $RAW -i $y $ENC $X/clips/$n.tmp.mp4; mv $X/clips/$n.tmp.mp4 $X/clips/$n.mp4; }
done
[ -n "$names" ] || { echo "post1227: no kept clip under $O"; exit 3; }
rm -f $X/meas/lxd.jsonl.tmp $X/meas/first.jsonl.tmp
for n in $names; do
  $PY -I $D/luma1227.py $X/meas/lxd.jsonl.tmp $O/$n.yuv $X/clips/$n.mp4
done
mv $X/meas/lxd.jsonl.tmp $X/meas/lxd.jsonl
CTL=$X/clips/lxd-a-d-s44.mp4; CL="a-d anchors only dense"
[ -s $CTL ] || { CTL=/home/smarton/fasth3/private/lx-fl-pops/repro/clips/lxhr-r-s44.mp4; CL="job 411 anchors only dense"; }
for n in $names; do
  k=${n#lxd-}; k=${k%-s44}; case=ex4; [ $k != x2a-d ] || case=ex2; [ $k != da-d ] || case=ex4dim; [ $k != bx2a-d ] || case=ex2bright
  if [ $k != a-d ] && [ ! -s $X/clips/pair-$k.mp4 ]; then
    ffmpeg -v error -y -threads 4 -i $CTL -i $X/clips/$n.mp4 -filter_complex \
"[0:v]split[a0][a1];[1:v]split[b0][b1];\
[a0]scale=640:366,drawtext=$T:text='$CL  %{n}'[a];[b0]scale=640:366,drawtext=$T:text='$k  %{n}'[b];\
[a1]format=gray,tblend=all_mode=difference,lutyuv=y='clip(val*8,0,255)',scale=640:366,format=yuv420p,drawtext=$T:text='change from the frame before x 8  %{eif\:n+1\:d}'[c];\
[b1]format=gray,tblend=all_mode=difference,lutyuv=y='clip(val*8,0,255)',scale=640:366,format=yuv420p,drawtext=$T:text='change from the frame before x 8  %{eif\:n+1\:d}'[d];\
[a][b]hstack[t];[c][d]hstack[u];[t][u]vstack" $ENC $X/clips/pair-$k.tmp.mp4
    mv $X/clips/pair-$k.tmp.mp4 $X/clips/pair-$k.mp4
  fi
  [ -s $X/look/strip-$k.png ] || ffmpeg -v error -y -threads 4 $RAW -i $O/$n.yuv -vf \
"select='eq(n,0)+eq(n,10)+eq(n,35)+eq(n,69)+eq(n,105)+eq(n,133)+eq(n,157)',scale=336:192,drawtext=$T:fontsize=12:text='$k',tile=7x1" \
    -frames:v 1 -update 1 $X/look/strip-$k.png
  for e in first:0 last:157; do
    w=${e%:*}; f=${e#*:}
    [ -s $X/look/$w-$k.png ] || ffmpeg -v error -y -threads 4 -i $R/frames/$case-$w.png $RAW -i $O/$n.yuv -filter_complex \
"[0:v]scale=1344:768,format=yuv420p,split[p0][p1];[1:v]select='eq(n,$f)',split[f0][f1];\
[p1][f1]blend=all_mode=difference,lutyuv=y='clip(val*4,0,255)':u=128:v=128,scale=448:256,drawtext=$T:fontsize=12:text='difference x 4'[d];\
[p0]scale=448:256,drawtext=$T:fontsize=12:text='$case $w picture'[p];[f0]scale=448:256,drawtext=$T:fontsize=12:text='$k frame $f'[q];[p][q][d]hstack=inputs=3" \
      -frames:v 1 -update 1 $X/look/$w-$k.png
  done
  $PY -I $D/first1227.py $X/meas/first.jsonl.tmp $k $O/$n.yuv $R/frames/$case-first.png $R/frames/$case-last.png
done
mv $X/meas/first.jsonl.tmp $X/meas/first.jsonl
echo "post1227 done:$names"
