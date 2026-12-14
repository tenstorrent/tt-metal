#!/bin/bash
# lx243.sh (task 1770): once the LightX2V 243-frame reference on yyz2-c31u02 (job lxlong243b) is done (out-n243/DONE):
# fetch it, check FILES.sha256, encode its lossless frames once with task 1419's line (the same line as lx107.sh), then
# line B1 with dark96.py and, through swap/read1770.sh (label ref-lx243, seed 44 only: its NOCLIP line for seed 42 is
# expected), with darkL.py at last frames 96, 120 and 194. Model-free, no device. Each stage is skipped when its output
# exists, so a rerun resumes. Exit 0: all done; 75: the fetch is not complete yet, run it again; other: stop.
cd /home/smarton/fasth3/tt-metal || exit 1
D=/home/smarton/fasth3/data/t1740/lx243; H=yyz2-c31u02; RD=/mnt/raid/smarton/fasth3-t1740/out-n243; N=243
PIC=/home/smarton/fasth3/data/t1431/frames/ex4-first.png; PY=python_env/bin/python; CPU=tt-project/harness/bin/fasth3-cpu
T=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp; REF=$D/ref-lx-n$N-s44.mp4; L=ref-lx243
mkdir -p $D/in
if [ ! -e $D/in/CHECKED ]; then
  rc=1
  for try in 1 2 3 4; do
    $T lock --cpu $H -- $T copy -- rsync -a --partial --inplace --timeout=120 -e "ssh -o BatchMode=yes -o ConnectTimeout=12" \
      $H:$RD/FILES.sha256 $H:$RD/record.json $H:$RD/render.log $H:$RD/progress.jsonl $H:$RD/final-latents.pt $H:$RD/frames.tar $D/in/
    rc=$?; [ $rc = 0 ] && break
    echo "fetch: try $try not complete (rc $rc), $(du -s --block-size=1M $D/in | cut -f1) MB here"
  done
  [ $rc = 0 ] || { echo "fetch: not complete after 4 tries: run again"; exit 75; }
  (cd $D/in && sha256sum -c FILES.sha256 > sha.txt 2>&1) || { echo "fetch: sha256 differs: $(grep -v ': OK' $D/in/sha.txt | head -3 | tr '\n' ' ')"; exit 2; }
  touch $D/in/CHECKED; echo "fetch: files equal to FILES.sha256"
fi
[ -z "${FETCH_ONLY:-}" ] || exit 0   # end1770.sh: the fetch first, the reads after its notes
if [ ! -s $REF ]; then
  n=$(tar -tf $D/in/frames.tar | grep -c -E '^frames/[0-9]{4}\.png$'); t=$(tar -tf $D/in/frames.tar | grep -c -v -E '^frames/$')
  [ "$n" = $N ] && [ "$t" = $N ] || { echo "untar: $n numbered png of $t entries, expected $N of $N"; exit 3; }
  mkdir -p $D/x && tar -xf $D/in/frames.tar -C $D/x --no-same-owner || exit 3
  $CPU /usr/bin/ffmpeg -nostdin -v error -y -threads 4 -framerate 24 -i $D/x/frames/%04d.png -an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p \
    -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24 $D/ref.tmp.mp4 2>> $D/err.txt && mv $D/ref.tmp.mp4 $REF || { echo "encode: failed, see $D/err.txt"; exit 4; }
  echo "encode: $(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 $REF) frames in $REF"
fi
[ -s $D/dark96-ref.txt ] || $CPU $PY -I tt-project/t1740/dark96.py $PIC $REF > $D/dark96-ref.txt 2>> $D/err.txt || { echo "dark96: failed, see $D/err.txt"; exit 5; }
$PY -I tt-project/t1740/b1any.py $D/dark96-ref.txt > $D/b1.txt 2>> $D/err.txt
S=/home/smarton/fasth3/data/t1740/swap/out/$L; mkdir -p $S && ln -sf $REF $S/$L-lex4s-n243-f4-a-s44.mp4
bash tt-project/t1740/swap/read1770.sh $L > $D/read.log 2>&1
grep -a '^ROW\|^MAX\|^PARTIAL' /home/smarton/fasth3/data/t1740/swap/read/port-$L.txt > $D/rows.txt
grep -q '^ROW' $D/rows.txt || { echo "read: no ROW line, see $D/read.log"; exit 6; }
echo "done: $(cat $D/rows.txt | tr '\n' ' ')"; echo "b1: $(grep 'B1 offset' $D/b1.txt | head -n 2 | tr '\n' ' ' | cut -c1-400)"
