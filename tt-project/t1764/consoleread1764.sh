#!/bin/bash
# consoleread1764.sh: reads TT Console's two owl start-picture clips (console1764.py) by line B1 and the window check.
# Two versions of each clip: "delivered" (Console's own x264 file as it came) and "enc" (the one encode step of task
# 1745's enc1745.sh: x264 veryfast crf 17, yuv420p, own size and frame rate; a second generation). CPU only, one process.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/adapter-v12-scene2/console
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; PIC=/home/smarton/fasth3/data/t1065/frames/c1-s42-first.png
mkdir -p $D/delivered $D/enc $D/rows $D/win-delivered $D/win-enc
for s in 42 43; do
  c=ttc-lx-ows-a-s$s
  [ -s $D/delivered/$c.mp4 ] || cp $D/clips/$c/$c.mp4 $D/delivered/$c.mp4
  [ -s $D/enc/$c.mp4 ] || { ffmpeg -nostdin -loglevel error -y -i $D/clips/$c/$c.mp4 -map 0:v -map 0:a? -c:a copy -c:v libx264 \
    -preset veryfast -crf 17 -pix_fmt yuv420p -threads 4 $D/enc/$c.tmp.mp4 && mv $D/enc/$c.tmp.mp4 $D/enc/$c.mp4; }
  for v in delivered enc; do
    $PY $T/t1757/dark1757.py $PIC $D/$v/$c.mp4 > $D/rows/$c.$v.dark.txt 2>> $D/rows/err.log || echo "dark failed $c $v"
  done
done
echo "== B1 (b1any.py), delivered"; $PY $T/t1740/b1any.py $D/rows/*.delivered.dark.txt 2>&1
echo "== B1 (b1any.py), enc";       $PY $T/t1740/b1any.py $D/rows/*.enc.dark.txt 2>&1
echo "== tags and means"; grep -h "tags range\|mean Y" $D/rows/*.dark.txt | cut -c1-260
for v in delivered enc; do echo "== windows, $v"; WIN1764_N=243 $PY $T/t1764/win1764.py $D/$v $PIC $D/win-$v 2>&1; done
echo "READ-END"
