#!/bin/bash
# Task 1966: after the blx04 job: copy the 6 card clips' sound + kit to yyz2-c31u02, measure there, fetch rows back.
set -eu
D=/home/smarton/fasth3/data/t1966; K=/home/smarton/fasth3/tt-metal/tt-project
H=yyz2-c31u02; R=/mnt/raid/smarton/fasth3-t1735/t1966
O=$D/out/cf/voice8; W=$D/stage/wav; mkdir -p "$W" "$D/rows"
for f in $O/audio-*-f8-s*.npy; do b=$(basename "$f"); cp "$f" "$W/${b#audio-}"; done
[ "$(ls $W | wc -l)" = 6 ]
ssh -o BatchMode=yes $H "mkdir -p $R/wav"
rsync -a -e "ssh -o BatchMode=yes" "$W/" $H:$R/wav/
rsync -a -e "ssh -o BatchMode=yes" $K/t1959/whose1959.py $K/t1946/extra1946.py $K/t1966/list1966.tsv $K/t1966/measure1966.sh $H:$R/
ssh -o BatchMode=yes $H "bash $R/measure1966.sh"
rsync -a -e "ssh -o BatchMode=yes" $H:$R/out $H:$R/whose.log $D/rows/
echo staged-measured
