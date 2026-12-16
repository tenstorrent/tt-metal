#!/bin/bash
# Task 1966, job R sound reads on yyz2-c31u02 (CPU only, nice 19): whose1959 on the 7 tracks, read1966p.py on all;
# rows fetched to data/t1966/rows/r. Tracks: card/hybrid plain 3 small + 1 full Euler seeds 46/43, hybrid voice long 4 forwards seeds 42/45/47.
set -eu
D=/home/smarton/fasth3/data/t1966; K=/home/smarton/fasth3/tt-metal/tt-project
H=yyz2-c31u02; B=/mnt/raid/smarton/fasth3-t1735; R=$B/t1966r
S=$D/stage/r; rm -rf "$S"; mkdir -p "$S/cardp" "$S/hybp" "$S/hybv" "$D/rows/r"
for f in $D/out/r/card-plain31/audio-p31-s*.npy; do b=$(basename "$f"); cp "$f" "$S/cardp/plain31-${b#audio-p31-}"; done
for f in $D/out/r/hybrid-plain31/audio-p31-s*.npy; do b=$(basename "$f"); cp "$f" "$S/hybp/plain31-${b#audio-p31-}"; done
for f in $D/out/r/hybrid-voice4/audio-long-f4-s*.npy; do b=$(basename "$f"); cp "$f" "$S/hybv/${b#audio-}"; done
[ "$(ls $S/cardp | wc -l)" = 2 ] && [ "$(ls $S/hybp | wc -l)" = 2 ] && [ "$(ls $S/hybv | wc -l)" = 3 ]
ssh -o BatchMode=yes $H "rm -rf $R; mkdir -p $R/wav $R/out"
rsync -a -e "ssh -o BatchMode=yes" "$S/cardp" "$S/hybp" "$S/hybv" $H:$R/wav/
rsync -a -e "ssh -o BatchMode=yes" $K/t1959/whose1959.py $K/t1966/list-r.tsv $K/t1966/read1966p.py /home/smarton/fasth3/data/t1942/in/voiceB-ref.wav $H:$R/
ssh -o BatchMode=yes $H "cd $B && nice -n 19 venv/bin/python -I $R/whose1959.py $B $R/list-r.tsv $R/out > $R/whose.log 2>&1; echo whose rc=\$?"
ssh -o BatchMode=yes $H "cd $B && nice -n 19 venv/bin/python -I $R/read1966p.py $R/voiceB-ref.wav $R/read.jsonl card=$R/out/rows.jsonl=$R/wav/cardp hybrid=$R/out/rows.jsonl=$R/wav/hybp > $R/readp.log 2>&1; echo readp rc=\$?"
ssh -o BatchMode=yes $H "cd $B && nice -n 19 venv/bin/python -I $R/read1966p.py $R/voiceB-ref.wav $R/readv.jsonl hybrid=$R/out/rows.jsonl=$R/wav/hybv > $R/readv.log 2>&1; echo readv rc=\$?"
rsync -a -e "ssh -o BatchMode=yes" $H:$R/out $H:$R/whose.log $H:$R/read.jsonl $H:$R/readp.log $H:$R/readv.jsonl $H:$R/readv.log "$D/rows/r/"
echo staged-r-done
