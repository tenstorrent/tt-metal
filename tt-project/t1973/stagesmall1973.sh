#!/bin/bash
# Task 1973: the small-Whisper read on yyz2-c31u02's host CPUs (no device). bash stagesmall1973.sh [threads]
set -euo pipefail
H=yyz2-c31u02; B=/mnt/raid/smarton/fasth3-t1735; R=$B/t1973
D=/home/smarton/fasth3/data/t1973; T=/home/smarton/fasth3/tt-metal/tt-project/t1973
rsync -a $T/small1973.py $T/words1973.py $T/list1973.tsv $H:$R/
ssh -o BatchMode=yes $H "cd $B && cat $R/out/words-hv.jsonl $R/out/words-p.jsonl > $R/out/words.jsonl && nice -n 19 venv/bin/python -I $R/small1973.py $B $R/list1973.tsv $R/out/words.jsonl $R/out/small.jsonl $R/dl-whisper-base,$R/dl-whisper-tiny ${1:-4} > $R/out/small.log 2>&1; tail -1 $R/out/small.log"
rsync -a $H:$R/out/small.jsonl $H:$R/out/small.log $D/rows/
echo staged-small-1973-done
