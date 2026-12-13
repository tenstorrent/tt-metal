#!/bin/bash
# same1740.sh: order of message id 5220, part b: the LightX2V start-picture clips that exist (tt-metal main, ours with the
# speed defaults off, ours as served, TT Console), each on one encode step (x264 veryfast crf 17 yuv420p, task 1712's), read
# with dark6.py. Run as: tt-project/harness/bin/fasth3-cpu bash tt-project/t1740/same1740.sh   (one process at a time, 4 threads)
set -u
R=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data/t1740/same-model; E=$D/enc; mkdir -p $E
PIC=/home/smarton/fasth3/data/t1431/frames/ex4-first.png
enc() { [ -s $E/$2.mp4 ] || { ffmpeg -nostdin -loglevel error -y -i "$1" -an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -threads 4 $E/$2.tmp.mp4 2>> $D/enc.err && mv $E/$2.tmp.mp4 $E/$2.mp4; }; }
SL=/home/smarton/fasth3/private/hyperflow-8fwd/size-length/clips
enc $SL/main-lx-ex4s-n243-f4-a-s44.lossless.mkv main-ef845e9e-s44
enc $SL/lx243-ex4s-n243-f4-a-s44.lossless.mkv ours-4e1ea29b-dense-s44
enc /home/smarton/fasth3/private/served-vs-dense/clips/lx-ex4s-10-f4-d-s44.mp4 ours-9cf21b09-alloff-s44
enc /home/smarton/fasth3/data/t1108/out/ef845e9eb28a-lx/main-lx-ex4-s42.mp4 main-ef845e9e-stretched-s42
enc /home/smarton/fasth3/data/t1108/out/ef845e9eb28a-lx/main-lx-ex4-s43.mp4 main-ef845e9e-stretched-s43
S=/home/smarton/fasth3/data/t1712/enc; C=/home/smarton/fasth3/data/console-lines/enc
$R/python_env/bin/python -I $R/tt-project/t1740/dark6.py $PIC \
  $E/main-ef845e9e-s44.mp4 $E/main-ef845e9e-stretched-s42.mp4 $E/main-ef845e9e-stretched-s43.mp4 \
  $E/ours-9cf21b09-alloff-s44.mp4 $E/ours-4e1ea29b-dense-s44.mp4 \
  $S/t1712lx-served-lex4s-n243-f4-a-s44.mp4 $S/t1712lx-served-lex4s-n243-f4-a-s42.mp4 $S/t1712lx-served-lex4s-n243-f4-a-s43.mp4 \
  $C/ttc-lx-ex4s-a-s44.mp4 $C/ttc-lx-ex4s-a-s42.mp4 $C/ttc-lx-ex4s-a-s43.mp4 > $D/dark6.txt 2> $D/dark6.err
echo "rc=$? rows=$(grep -c 'tags range=' $D/dark6.txt) loadavg=$(cut -d' ' -f1-3 /proc/loadavg)"
