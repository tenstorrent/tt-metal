#!/bin/bash
# Task 1973: the stretch read on yyz2-c31u02's host CPUs (no device). bash stageseg1973.sh <list.tsv> <words rows name> <out name> [threads]
set -euo pipefail
H=yyz2-c31u02; B=/mnt/raid/smarton/fasth3-t1735; R=$B/t1973
T=/home/smarton/fasth3/tt-metal/tt-project/t1973; D=/home/smarton/fasth3/data/t1973
rsync -a $T/seg1973.py $T/words1973.py $T/$1 $H:$R/
ssh -o BatchMode=yes $H "cd $B && nice -n 19 venv/bin/python -I $R/seg1973.py $B $R/$1 $R/out/$2.jsonl $R/out/$3.jsonl ${4:-4} > $R/out/$3.log 2>&1; tail -1 $R/out/$3.log | cut -c1-200"
rsync -a $H:$R/out/$3.jsonl $H:$R/out/$3.log $D/rows/
echo staged-seg-1973-done
