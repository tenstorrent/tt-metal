#!/bin/bash
# Task 1966 job 3: after the blx04 length job: copy the 12 clips' sound + kit to yyz2-c31u02, measure there (CPU, under ttp lock --cpu), fetch rows back.
set -eu
D=/home/smarton/fasth3/data/t1966l; K=/home/smarton/fasth3/tt-metal/tt-project
H=yyz2-c31u02; R=/mnt/raid/smarton/fasth3-t1735/t1966l
O=$D/out/len/voice8; W=$D/stage/wav; mkdir -p "$W" "$D/rows"
: > $D/stage/list1966l.tsv
for f in $O/audio-*-f8-s*.npy; do
  b=$(basename "$f"); n=${b#audio-}; n=${n%.npy}          # e.g. length-5-f8-s43
  p=${n%-f8-s*}; s=${n##*-s}
  cp "$f" "$W/$n.npy"
  printf 'l-%s\tt1966l/wav/%s.npy\t-\t-\tvoice\t%s\t8\t%s\tlength job, voice unshifted, pictures not offset\n' "$n" "$n" "$s" "$p" >> $D/stage/list1966l.tsv
done
ssh -o BatchMode=yes $H "mkdir -p $R/wav"
rsync -a -e "ssh -o BatchMode=yes" "$W/" $H:$R/wav/
rsync -a -e "ssh -o BatchMode=yes" $K/t1959/whose1959.py $K/t1946/extra1946.py $D/stage/list1966l.tsv $K/t1966/len/measure1966l.sh $H:$R/
ssh -o BatchMode=yes $H "bash $R/measure1966l.sh"
rsync -a -e "ssh -o BatchMode=yes" $H:$R/out $H:$R/whose.log $D/rows/
echo staged-measured
