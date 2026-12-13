#!/bin/bash
# fetch1756.sh <man|woman>: brings that picture's clips (the tree's own mp4 files, about 6.7 MB each) from
# yyz2-d30u08 to the project host for the pairs and VBench. Files only, under the box's cpu-only lock.
set -uo pipefail
PIC=${1:?man or woman}; D=/home/smarton/fasth3/data/voice-cardfile; BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08
mkdir -p $D/out; rc=0
for L in $PIC-v1t $PIC-card; do
  mkdir -p $D/out/$L/clips
  ttp lock --cpu --timeout 300 $BOX -- rsync -a --timeout=120 -e "ssh -o BatchMode=yes" $BOX:$T/t1756/out/$L/clips/ $D/out/$L/clips/ || rc=$?
  echo "fetch1756: $L $(ls $D/out/$L/clips | grep -c mp4) clips here, rc $rc"
done
exit $rc
