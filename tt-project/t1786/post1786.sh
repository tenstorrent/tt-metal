#!/bin/bash
# t1786: puts the labelled pairs (reference | plain twin | cell) of a cell under the private folder as playable mp4.
# The reader wrote either pair-s<seed>.mp4 on the box or pair-s<seed>/NNN.jpg (no encoder in the box venv): the frames
# are then encoded here, one process through fasth3-cpu. Use: post1786.sh <pictures|video>
set -u
CELL=${1:?cell}; R=/home/smarton/fasth3/tt-metal
RD=/home/smarton/fasth3/data/ref-cells-erosmax/out/$CELL/read; P=/home/smarton/fasth3/private/fl2v-ref/cells-erosmax
case $CELL in pictures) NAME=erosmax-pictures ;; video) NAME=erosmax-video-ref ;; *) exit 2 ;; esac
mkdir -p $P
for s in 42 43 44; do
  o=$P/$NAME-s$s-pair.mp4
  if [ -e $RD/pair-s$s.mp4 ]; then cp -f $RD/pair-s$s.mp4 $o
  elif [ -e $RD/pair-s$s/done ]; then
    $R/tt-project/harness/bin/fasth3-cpu ffmpeg -nostdin -loglevel error -y -framerate 24 -i $RD/pair-s$s/%03d.jpg \
      -c:v libx264 -crf 18 -preset veryfast -pix_fmt yuv420p -movflags +faststart $o.tmp.mp4 && mv -f $o.tmp.mp4 $o
  else echo "post1786 $CELL s$s: no pair"; continue; fi
  for g in ref fl; do for k in strip mid; do [ -e $RD/$g-s$s-$k.jpg ] && cp -f $RD/$g-s$s-$k.jpg $P/$NAME-s$s-$([ $g = ref ] && echo cell || echo twin)-$k.jpg; done; done
  echo "post1786 $o $(stat -c %s $o 2> /dev/null) bytes"
done
