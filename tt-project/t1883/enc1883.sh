#!/bin/bash
# task 1883: bring one clip to the three equal encodes on blx04 (PyAV of venv-ref, one encoder for every clip).
#   enc1883.sh NAME yuv FILE.mp4     a clip with no codec loss (x264 qp 0, yuv420p): decoded to raw yuv420p, exact
#   enc1883.sh NAME frames DIR       the authors' PNG frames
# Writes $OUT/NAME-{lossless,one-enc,crf23}.mp4. Run through tt-project/harness/bin/fasth3-cpu. No device, no model.
set -u
R=/home/smarton/fasth3/tt-metal
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
OUT=/home/smarton/fasth3/data/flash-drift/t1883/clips
mkdir -p $OUT
name=$1 kind=$2 src=$3
if [ "$kind" = yuv ]; then
  ffmpeg -v error -nostdin -y -threads 2 -i "$src" -f rawvideo -pix_fmt yuv420p $OUT/$name.yuv || exit 1
  in="--yuv $OUT/$name.yuv --size 1344x768"
else
  in="--frames $src"
fi
for m in lossless:lossless served:one-enc crf23:crf23; do
  $PY -I $R/tt-project/t1792/enc1792.py $in --out $OUT/$name-${m#*:}.mp4 --mode ${m%%:*} || exit 1
done
[ "$kind" = yuv ] && rm -f $OUT/$name.yuv
sha256sum $OUT/$name-*.mp4 | cut -c1-16,65-
