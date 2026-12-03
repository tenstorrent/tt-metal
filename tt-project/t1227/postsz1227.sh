#!/bin/bash
# postsz1227.sh: the CPU steps for task #1227's sized clips under out/lxd (drive_t1227.py SIZES: clips at another size
# or length than job 411's). Per clip: the served encode (x264 veryfast crf 17, 24 fps, no filter, no sharpen, no
# sound) -> clips/<name>.mp4; mean luma and luma spread per frame of the lossless frames and of that export
# (luma1227.py) -> meas/lxz.jsonl; seven stills in a row -> look/strip-<token>.png; the first and last frames against
# the two pictures (first1227.py) -> meas/lxz-first.jsonl. Nothing here times anything.
# Run: tt-project/harness/bin/fasth3-cpu bash postsz1227.sh
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1227; O=$R/out/lxd; X=${T1227_POST_X:-/home/smarton/fasth3/private/lx-ref-dark}
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; F=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
ENC="-an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv -r 24"
T="fontfile=$F:x=6:y=6:fontsize=12:fontcolor=white:box=1:boxcolor=black@0.6"
mkdir -p $X/clips $X/meas $X/look
rm -f $X/meas/lxz.jsonl.tmp $X/meas/lxz-first.jsonl.tmp; names=
for e in sa-d:448x256:124:ex4s sl-d:448x256:158:ex4s ha-d:896x512:124:ex4h f22a-d:1344x768:22:ex4 f124a-d:1344x768:124:ex4 sp-d:448x256:124:ex4s fp-d:1344x768:158:ex4; do
  IFS=: read -r k s f case <<< "$e"; n=lxd-$k-s44
  [ -s $O/$n.json ] && [ -s $O/$n.yuv ] || continue
  names="$names $n"; RAW="-f rawvideo -pix_fmt yuv420p -s $s -r 24"
  [ -s $X/clips/$n.mp4 ] || { ffmpeg -v error -y -threads 4 $RAW -i $O/$n.yuv $ENC $X/clips/$n.tmp.mp4; mv $X/clips/$n.tmp.mp4 $X/clips/$n.mp4; }
  T1227_SIZE=$s $PY -I $D/luma1227.py $X/meas/lxz.jsonl.tmp $O/$n.yuv $X/clips/$n.mp4
  l=$((f - 1))
  [ -s $X/look/strip-$k.png ] || ffmpeg -v error -y -threads 4 $RAW -i $O/$n.yuv -vf \
"select='eq(n,0)+eq(n,$((l / 16)))+eq(n,$((l * 2 / 9)))+eq(n,$((l * 7 / 16)))+eq(n,$((l * 2 / 3)))+eq(n,$((l * 27 / 32)))+eq(n,$l)',scale=336:192,drawtext=$T:text='$k $s $f frames',tile=7x1" \
    -frames:v 1 -update 1 $X/look/strip-$k.png
  T1227_SIZE=$s $PY -I $D/first1227.py $X/meas/lxz-first.jsonl.tmp $k $O/$n.yuv $R/frames/$case-first.png $R/frames/$case-last.png
done
[ -n "$names" ] || { echo "postsz1227: no sized clip kept under $O"; exit 3; }
mv $X/meas/lxz.jsonl.tmp $X/meas/lxz.jsonl; mv $X/meas/lxz-first.jsonl.tmp $X/meas/lxz-first.jsonl
echo "postsz1227 done:$names"
