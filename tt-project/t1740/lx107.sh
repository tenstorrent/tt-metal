#!/bin/bash
# lx107.sh: once the LightX2V 107-frame reference on yyz2-c31u02 is done (out/DONE): fetch it, check FILES.sha256,
# encode its lossless frames once with task 1419's line (post1420.sh line 28, word for word), then line B1
# (dark96.py, b1any.py) and lines A and B2 (first.py, read only) beside the twins. Each stage is skipped when its
# output exists, so a rerun resumes. Exit 0: all done; 75: the fetch is not complete yet, run it again; other: stop.
cd /home/smarton/fasth3/tt-metal || exit 1
D=/home/smarton/fasth3/data/t1740/lx107; H=yyz2-c31u02; RD=/mnt/raid/smarton/fasth3-t1740/out
PIC=/home/smarton/fasth3/data/t1431/frames/ex4-first.png; PY=python_env/bin/python; CPU=tt-project/harness/bin/fasth3-cpu
REF=$D/ref-lx-n107-s44.mp4
mkdir -p $D/in
if [ ! -e $D/in/CHECKED ]; then
  ttp lock --cpu $H -- timeout 270 rsync -a --partial --inplace -e "ssh -o BatchMode=yes -o ConnectTimeout=12" \
    $H:$RD/FILES.sha256 $H:$RD/record.json $H:$RD/render.log $H:$RD/progress.jsonl $H:$RD/final-latents.pt $H:$RD/frames.tar $D/in/
  rc=$?
  [ $rc = 0 ] || { echo "fetch: not complete (rc $rc), $(du -s --block-size=1M $D/in | cut -f1) MB here: run again"; exit 75; }
  (cd $D/in && sha256sum -c FILES.sha256 > sha.txt 2>&1) || { echo "fetch: sha256 differs: $(grep -v ': OK' $D/in/sha.txt | head -3 | tr '\n' ' ')"; exit 2; }
  touch $D/in/CHECKED; echo "fetch: files equal to FILES.sha256"
fi
if [ ! -s $REF ]; then
  n=$(tar -tf $D/in/frames.tar | grep -c -E '^frames/[0-9]{4}\.png$'); t=$(tar -tf $D/in/frames.tar | grep -c -v -E '^frames/$')
  [ "$n" = 107 ] && [ "$t" = 107 ] || { echo "untar: $n numbered png of $t entries, expected 107 of 107"; exit 3; }
  rm -rf $D/x && mkdir $D/x && tar -xf $D/in/frames.tar -C $D/x --no-same-owner || exit 3
  $CPU /usr/bin/ffmpeg -nostdin -v error -y -threads 4 -framerate 24 -i $D/x/frames/%04d.png -an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p \
    -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24 $D/ref.tmp.mp4 2>> $D/err.txt && mv $D/ref.tmp.mp4 $REF || { echo "encode: failed, see $D/err.txt"; exit 4; }
  echo "encode: $(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 $REF) frames in $REF"
fi
[ -s $D/dark96-ref.txt ] || $CPU $PY -I tt-project/t1740/dark96.py $PIC $REF > $D/dark96-ref.txt 2>> $D/err.txt || { echo "dark96: failed, see $D/err.txt"; exit 5; }
$PY -I tt-project/t1740/b1any.py $D/dark96-ref.txt $D/dark96-twins.txt > $D/b1.txt 2>> $D/err.txt
touch $D/first.txt
while read -r tag clip; do
  grep -q "^$tag " $D/first.txt && continue
  r=$($CPU $PY -I /home/smarton/chat-run/first.py $PIC $clip 2>> $D/err.txt | tail -1); echo "$tag $r" >> $D/first.txt
done <<L
lx-ref107-s44 $REF
lx-served-s44 /home/smarton/fasth3/data/t1712/enc/t1712lx-served-lex4s-n243-f4-a-s44.mp4
lx-console-s44 /home/smarton/fasth3/data/console-lines/enc/ttc-lx-ex4s-a-s44.mp4
L
echo "done: $D/b1.txt ($(grep -c . $D/b1.txt) lines), $D/first.txt ($(grep -c . $D/first.txt) rows)"
