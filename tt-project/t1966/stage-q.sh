#!/bin/bash
# Task 1966, job Q (seeds 42/45/47, 4 forwards): sound reads on yyz2-c31u02 (CPU only, nice 19): whose1959 on all 12 tracks,
# read1966p.py on the plain ones, read1966.py on the card voice ones; rows fetched to data/t1966/rows/q.
set -eu
D=/home/smarton/fasth3/data/t1966; K=/home/smarton/fasth3/tt-metal/tt-project
H=yyz2-c31u02; B=/mnt/raid/smarton/fasth3-t1735; R=$B/t1966q
S=$D/stage/q; rm -rf "$S"; mkdir -p "$S/cardp" "$S/hybp" "$S/cardv" "$D/rows/q"
for f in $D/out/q/card-plain4/audio-p1-s*.npy; do b=$(basename "$f"); cp "$f" "$S/cardp/plain4-${b#audio-p1-}"; done
for f in $D/out/q/hybrid-plain4/audio-p1-s*.npy; do b=$(basename "$f"); cp "$f" "$S/hybp/plain4-${b#audio-p1-}"; done
for f in $D/out/q/card-voice4/audio-*-f4-s*.npy; do b=$(basename "$f"); cp "$f" "$S/cardv/${b#audio-}"; done
[ "$(ls $S/cardp | wc -l)" = 3 ] && [ "$(ls $S/hybp | wc -l)" = 3 ] && [ "$(ls $S/cardv | wc -l)" = 6 ]
ssh -o BatchMode=yes $H "rm -rf $R; mkdir -p $R/wav $R/out"
rsync -a -e "ssh -o BatchMode=yes" "$S/cardp" "$S/hybp" "$S/cardv" $H:$R/wav/
rsync -a -e "ssh -o BatchMode=yes" $K/t1959/whose1959.py $K/t1966/list-q.tsv $K/t1966/read1966.py $K/t1966/read1966p.py /home/smarton/fasth3/data/t1942/in/voiceB-ref.wav $H:$R/
ssh -o BatchMode=yes $H "cd $B && nice -n 19 venv/bin/python -I $R/whose1959.py $B $R/list-q.tsv $R/out > $R/whose.log 2>&1; echo whose rc=\$?"
ssh -o BatchMode=yes $H "cd $B && nice -n 19 venv/bin/python -I $R/read1966p.py $R/voiceB-ref.wav $R/readp.jsonl card=$R/out/rows.jsonl=$R/wav/cardp hybrid=$R/out/rows.jsonl=$R/wav/hybp > $R/readp.log 2>&1; echo readp rc=\$?"
ssh -o BatchMode=yes $H "cd $B && nice -n 19 venv/bin/python -I $R/read1966.py $R/voiceB-ref.wav $R/readv.jsonl card=$R/out/rows.jsonl=$R/wav/cardv > $R/readv.log 2>&1; echo readv rc=\$?"
rsync -a -e "ssh -o BatchMode=yes" $H:$R/out $H:$R/whose.log $H:$R/readp.jsonl $H:$R/readp.log $H:$R/readv.jsonl $H:$R/readv.log "$D/rows/q/"
echo staged-q-done
