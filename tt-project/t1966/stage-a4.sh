#!/bin/bash
# Task 1966, job A4 (4 forwards): copy the 12 clips' sound (card 6, hybrid 6: long from job 049, short from job 033) + kit to
# yyz2-c31u02, run whose1959 + extra1946 + read1966 there (CPU only, nice 19), fetch rows back to data/t1966/rows/a4.
set -eu
D=/home/smarton/fasth3/data/t1966; K=/home/smarton/fasth3/tt-metal/tt-project
H=yyz2-c31u02; B=/mnt/raid/smarton/fasth3-t1735; R=$B/t1966a4
S=$D/stage/a4; rm -rf "$S"; mkdir -p "$S/card" "$S/hyb" "$D/rows/a4"
for f in $D/out/a4/card-voice4/audio-*-f4-s*.npy; do b=$(basename "$f"); cp "$f" "$S/card/${b#audio-}"; done
for f in $D/out/a4/hybrid-voice4/audio-*-f4-s*.npy /home/smarton/fasth3/data/t1964/out/pj/voice8/audio-short-f4-s*.npy; do b=$(basename "$f"); cp "$f" "$S/hyb/${b#audio-}"; done
[ "$(ls $S/card | wc -l)" = 6 ] && [ "$(ls $S/hyb | wc -l)" = 6 ]
ssh -o BatchMode=yes $H "rm -rf $R; mkdir -p $R/wav $R/out"
rsync -a -e "ssh -o BatchMode=yes" "$S/card" "$S/hyb" $H:$R/wav/
rsync -a -e "ssh -o BatchMode=yes" $K/t1959/whose1959.py $K/t1966/list-a4.tsv $K/t1966/read1966.py /home/smarton/fasth3/data/t1942/in/voiceB-ref.wav $H:$R/
ssh -o BatchMode=yes $H "cd $B && nice -n 19 venv/bin/python -I $R/whose1959.py $B $R/list-a4.tsv $R/out > $R/whose.log 2>&1; echo whose rc=\$?"
ssh -o BatchMode=yes $H "cd $B && nice -n 19 venv/bin/python -I $R/read1966.py $R/voiceB-ref.wav $R/read.jsonl card=$R/out/rows.jsonl=$R/wav/card hybrid=$R/out/rows.jsonl=$R/wav/hyb > $R/read.log 2>&1; echo read rc=\$?"
rsync -a -e "ssh -o BatchMode=yes" $H:$R/out $H:$R/whose.log $H:$R/read.jsonl $H:$R/read.log "$D/rows/a4/"
echo staged-a4-done
