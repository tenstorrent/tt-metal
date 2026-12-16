#!/bin/bash
# Task 1966, job Q: reference-sample words under Whisper medium/base/tiny on the 12 new clips (CPU only, yyz2-c31u02, nice 19).
# Uses task 1973's refwords1973.py; rows -> data/t1966/rows/q/refq.jsonl
set -euo pipefail
H=yyz2-c31u02; B=/mnt/raid/smarton/fasth3-t1735; R=$B/t1973
D=/home/smarton/fasth3/data; T=/home/smarton/fasth3/tt-metal/tt-project; E="ssh -o BatchMode=yes"
$E $H "mkdir -p $R/t1966/q"
rsync -a -e "$E" $D/t1966/stage/q/cardv $D/t1966/stage/q/cardp $D/t1966/stage/q/hybp $H:$R/t1966/q/
rsync -a -e "$E" $T/t1973/refwords1973.py $T/t1973/words1973.py $T/t1966/listref-q.tsv $D/t1973/voiceB-ref.wav $H:$R/
$E $H "cd $B && nice -n 19 venv/bin/python -I $R/refwords1973.py $R $R/listref-q.tsv $R/voiceB-ref.wav $R/out/refq.jsonl medium=$B/dl-whisper,base=$R/dl-whisper-base,tiny=$R/dl-whisper-tiny 4 > $R/out/refq.log 2>&1; tail -n 2 $R/out/refq.log | cut -c1-200"
rsync -a -e "$E" $H:$R/out/refq.jsonl $H:$R/out/refq.log $D/t1966/rows/q/
echo staged-refq-done
