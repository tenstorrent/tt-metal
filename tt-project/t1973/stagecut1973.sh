#!/bin/bash
# Task 1973: the timed cut recipe on yyz2-c31u02's host CPUs (no device). bash stagecut1973.sh <small model dir name> <out name> [threads]
set -euo pipefail
H=yyz2-c31u02; B=/mnt/raid/smarton/fasth3-t1735; R=$B/t1973
T=/home/smarton/fasth3/tt-metal/tt-project/t1973; D=/home/smarton/fasth3/data/t1973
rsync -a $T/cut1973.py $T/seg1973.py $T/words1973.py $T/list1973.tsv $H:$R/
ssh -o BatchMode=yes $H "cd $B && nice -n 19 venv/bin/python -I $R/cut1973.py $B $R/list1973.tsv $R/out/$2.jsonl $R/$1 ${3:-4} > $R/out/$2.log 2>&1; tail -1 $R/out/$2.log | cut -c1-200"
rsync -a $H:$R/out/$2.jsonl $H:$R/out/$2.log $D/rows/
echo staged-cut-1973-done
