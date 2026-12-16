#!/bin/bash
# Task 1966, job R voice-twin sound read (rerun with the skip-missing read1966p.py) on yyz2-c31u02, CPU only.
set -u
K=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1966
H=yyz2-c31u02; R=/mnt/raid/smarton/fasth3-t1735/t1966r; B=/mnt/raid/smarton/fasth3-t1735
rsync -a -e "ssh -o BatchMode=yes" $K/t1966/read1966p.py $H:$R/
ssh -o BatchMode=yes $H "cd $B && nice -n 19 venv/bin/python -I $R/read1966p.py $R/voiceB-ref.wav $R/readv.jsonl hybrid=$R/out/rows.jsonl=$R/wav/hybv > $R/readv.log 2>&1; echo readv rc=\$?"
rsync -a -e "ssh -o BatchMode=yes" $H:$R/readv.jsonl $H:$R/readv.log "$D/rows/r/"
