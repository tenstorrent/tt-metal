#!/bin/bash
# task 1956: copies only, no device. Brings the rows, logs, clips and sound of the shifted-voice job back from
# yyz2-c21u08 (my own folder there), then puts the sound on yyz2-c31u02 under a label of its own for the speaker
# measure (task 1949's runner work/run1949n.sh <label>, CPU only).
#   fetch1956c.sh [label] [out folders, default sv*] [mark put before -s<seed> in the name, default none]
set -uo pipefail
BOX=yyz2-c21u08; Q=/mnt/raid/smarton/fasth3-c21u08/t1956; D=/home/smarton/fasth3/data/t1956/c21
M=yyz2-c31u02; R=/mnt/raid/smarton/fasth3-t1735; LAB=${1:-e1956a}; G=${2:-sv*}; X=${3:-}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
mkdir -p $D/out $D/jobs || exit 2
rsync -a -e "$SSH" --exclude '*.py' --exclude stop $BOX:$Q/out/ $D/out/ || { echo "fetch: no route or no out folder"; exit 1; }
rsync -a -e "$SSH" $BOX:$Q/jobs/ $D/jobs/ || exit 1
n=0
$SSH $M "mkdir -p $R/clips/$LAB/wav" || { echo "fetch: no route to $M"; exit 1; }
for f in $D/out/$G/voice8/audio-*.npy; do
  [ -e "$f" ] || continue
  b=$(basename $f); b=${b#audio-}; scp -q -o BatchMode=yes $f $M:$R/clips/$LAB/wav/${b/-s/$X-s} || exit 1; n=$((n + 1))
done
echo "fetch: clips $(ls $D/out/*/*/*.mp4 2> /dev/null | wc -l), sound files on $M: $n"
echo FETCH_DONE
