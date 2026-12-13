#!/bin/bash
# fetchyuv1740.sh: on the project host. The lane has no ffmpeg, so the swap job's two lossless yuv420 planes (165 MB
# each) come here with `ttp copy rsync`, are encoded with the one-encode line and read with dark96.py (line B1).
set -u
R=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data/t1740/swap; B=$(cat $D/jobs/swap.box)
T=/mnt/raid/smarton/fasth3-${B#yyz2-}/t1740; SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"
N=t1740lx-served-lex4s-n107-f4-a-s44; PIC=/home/smarton/fasth3/data/t1431/frames/ex4-first.png
X264="-an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
mkdir -p $D/yuv $D/enc $D/read
for try in 1 2 3 4 5 6; do
  ttp copy -- rsync -a -z --partial -e "$SSH" $B:$T/out/t1740lx-served/frames/$N.yuv $B:$T/out/t1740lx-served/frames/$N.authors-rows.yuv $D/yuv/ && break
  echo "fetchyuv1740: rsync try $try rc $?"; sleep 20
done
cd $R
for s in "" .authors-rows; do
  y=$D/yuv/$N$s.yuv; [ "$(stat -c %s $y 2>/dev/null)" = 165666816 ] || { echo "fetchyuv1740: bad size $y"; exit 6; }
  echo "$(sha256sum < $y | cut -c1-16) $N$s.yuv"
  tt-project/harness/bin/fasth3-cpu ffmpeg -nostdin -v error -y -threads 4 -f rawvideo -pix_fmt yuv420p -s 1344x768 -framerate 24 -i $y $X264 $D/enc/$N$s.x264.mp4 || exit 5
done
tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1740/dark96.py $PIC $D/enc/$N.x264.mp4 $D/enc/$N.authors-rows.x264.mp4 > $D/read/dark96-x264.txt 2> $D/read/dark96-x264.err
echo "fetchyuv1740: $(grep -c 'bright end' $D/read/dark96-x264.txt) fit lines"
