#!/bin/bash
# xread4s1740.sh (copy of xdec/xread1740.sh for the 4 s clip of the swap job): once xdec4s on yyz2-c31u02 is done: fetch its 107 lossless frames,
# check FILES.sha256, encode them once with task 1419's line (post1420.sh line 28, word for word), encode the first
# 107 frames of the device's own decode of the same rows (the kept .yuv planes) with the same line, then line B1
# (dark96.py, b1any.py) beside the reference and the twins, and lines A and B2 (first.py, read only). Each stage is
# skipped when its output exists, so a rerun resumes. Exit 0: all done; 75: the fetch is not complete, run it again.
cd /home/smarton/fasth3/tt-metal || exit 1
D=/home/smarton/fasth3/data/t1740/swap/xdec4s-read; H=yyz2-c31u02; RD=/mnt/raid/smarton/fasth3-t1740/xdec4s/out
L=/home/smarton/fasth3/data/t1740/lx107
PIC=/home/smarton/fasth3/data/t1431/frames/ex4-first.png; PY=python_env/bin/python; CPU=tt-project/harness/bin/fasth3-cpu
YUV=/home/smarton/fasth3/data/t1740/swap/yuv/t1740lx-served-lex4s-n107-f4-a-s44.yuv
XD=$D/xdec-lx-n107-s44.mp4; OWN=$D/own-lx-n107-s44.mp4
X264="-an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
mkdir -p $D/in
if [ ! -e $D/in/CHECKED ]; then
  ttp lock --cpu $H -- timeout 270 rsync -a --partial --inplace -e "ssh -o BatchMode=yes -o ConnectTimeout=12" \
    $H:$RD/FILES.sha256 $H:$RD/record.json $H:$RD/xdec.log $H:$RD/frames-keep.tar $D/in/
  rc=$?
  [ $rc = 0 ] || { echo "fetch: not complete (rc $rc), $(du -s --block-size=1M $D/in | cut -f1) MB here: run again"; exit 75; }
  (cd $D/in && sha256sum -c FILES.sha256 > sha.txt 2>&1) || { echo "fetch: sha256 differs: $(grep -v ': OK' $D/in/sha.txt | head -3 | tr '\n' ' ')"; exit 2; }
  touch $D/in/CHECKED; echo "fetch: files equal to FILES.sha256"
fi
if [ ! -s $XD ]; then
  n=$(tar -tf $D/in/frames-keep.tar | grep -c -E '^frames/[0-9]{4}\.png$'); t=$(tar -tf $D/in/frames-keep.tar | grep -c -v -E '^frames/$')
  [ "$n" = 107 ] && [ "$t" = 107 ] || { echo "untar: $n numbered png of $t entries, expected 107 of 107"; exit 3; }
  rm -rf $D/x && mkdir $D/x && tar -xf $D/in/frames-keep.tar -C $D/x --no-same-owner || exit 3
  $CPU /usr/bin/ffmpeg -nostdin -v error -y -threads 4 -framerate 24 -i $D/x/frames/%04d.png $X264 $D/xd.tmp.mp4 2>> $D/err.txt \
    && mv $D/xd.tmp.mp4 $XD || { echo "encode: failed, see $D/err.txt"; exit 4; }
  echo "encode: $(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 $XD) frames in $XD"
fi
if [ ! -s $OWN ]; then
  [ "$(stat -c %s $YUV)" = 165666816 ] || { echo "own decode: $YUV has not 107 frames of 1344x768 yuv420"; exit 4; }
  $CPU /usr/bin/ffmpeg -nostdin -v error -y -threads 4 -f rawvideo -pix_fmt yuv420p -s 1344x768 -framerate 24 -i $YUV -frames:v 107 $X264 $D/own.tmp.mp4 2>> $D/err.txt \
    && mv $D/own.tmp.mp4 $OWN || { echo "encode of the device's own decode: failed, see $D/err.txt"; exit 4; }
  echo "encode: $(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 $OWN) frames in $OWN"
fi
[ -s $D/dark96-x.txt ] || $CPU $PY -I tt-project/t1740/dark96.py $PIC $XD $OWN > $D/dark96-x.txt 2>> $D/err.txt || { echo "dark96: failed, see $D/err.txt"; exit 5; }
$PY -I tt-project/t1740/b1any.py $D/dark96-x.txt $L/dark96-ref.txt $L/dark96-twins.txt > $D/b1.txt 2>> $D/err.txt
touch $D/first.txt
while read -r tag clip; do
  grep -q "^$tag " $D/first.txt && continue
  r=$($CPU $PY -I /home/smarton/chat-run/first.py $PIC $clip 2>> $D/err.txt | tail -1); echo "$tag $r" >> $D/first.txt
done <<L2
lx-xdec-n107-s44 $XD
lx-own-n107-s44 $OWN
L2
echo "done: $D/b1.txt ($(grep -c . $D/b1.txt) lines), $D/first.txt ($(grep -c . $D/first.txt) rows)"
