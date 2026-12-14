#!/bin/bash
# task 1883: the three 6-step text clips (authors' fp32, authors' bf16, ours from the device) at three equal encodes,
# still-area flicker on fair block sets. CPU only, blx04, each step through fasth3-cpu.
#   run1883.sh enc      bf16 PNG frames -> the three encodes (fp32 and ours: enc1883.sh NAME yuv CLIP-lossless.mp4)
#   run1883.sh tables   flickfair1883.py at each encode -> $OUT/{lossless,crf20,crf23}.{txt,json}, and the pair of
#                       fp32 and ours as task 1792 encoded it on yyz2-c21u08 (24 threads) -> $OUT/crf23-24threads.*
set -u
R=/home/smarton/fasth3/tt-metal
X=$R/tt-project/t1883
CPU=$R/tt-project/harness/bin/fasth3-cpu
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
C=/home/smarton/fasth3/data/flash-drift/t1883/clips
B=/home/smarton/fasth3/data/flash-authors-ref/bf16-flicker
OUT=/home/smarton/fasth3/data/flash-drift/t1843/rows/flicker-fair
CON=/home/smarton/fasth3/data/flash-still/console-text/clips/ttc-lx-st1s-t-s42/ttc-lx-st1s-t-s42.mp4
case ${1:-} in
enc)
  n=$(ls /home/smarton/fasth3/data/flash-drift/t1883/bf16-frames/[0-9][0-9][0-9][0-9].png | wc -l)
  [ "$n" = 107 ] || { echo "bf16 frames: $n of 107"; exit 1; }
  $CPU $X/enc1883.sh bf16 frames /home/smarton/fasth3/data/flash-drift/t1883/bf16-frames ;;
tables)
  mkdir -p $OUT
  for m in lossless:lossless:"no codec loss (x264 veryfast qp 0)" crf20:one-enc:"x264 ultrafast crf 20 (our export)" \
           crf23:crf23:"x264 defaults crf 23 (the authors' export, Console)"; do
    IFS=: read -r tag file label <<<"$m"
    other=; [ $tag = crf23 ] && other="--other console=$CON"
    $CPU $PY -I $X/flickfair1883.py --clip fp32=$C/fp32-$file.mp4 --clip bf16=$C/bf16-$file.mp4 --clip ours=$C/ours-$file.mp4 \
      $other --label "$label" --out $OUT/$tag.json > $OUT/$tag.txt.tmp || exit 1
    mv $OUT/$tag.txt.tmp $OUT/$tag.txt
  done
  $CPU $PY -I $X/flickfair1883.py --clip fp32=$B/fp32six-crf23.mp4 --clip ours=$B/ourssix-crf23.mp4 \
    --label "x264 defaults crf 23, the encode of task 1792 on yyz2-c21u08 (24 encoder threads; here 12)" \
    --out $OUT/crf23-24threads.json > $OUT/crf23-24threads.txt.tmp || exit 1
  mv $OUT/crf23-24threads.txt.tmp $OUT/crf23-24threads.txt
  cat $OUT/lossless.txt $OUT/crf20.txt $OUT/crf23.txt $OUT/crf23-24threads.txt ;;
*) echo "usage: run1883.sh enc|tables"; exit 2 ;;
esac
