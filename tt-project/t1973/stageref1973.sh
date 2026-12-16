#!/bin/bash
# Task 1973: reference-sample words under three Whisper sizes, on yyz2-c31u02's host CPUs (no device).
# Task 1966's tracks are read from its data folder on blx04 and copied into this task's own folder on the box.
#   bash stageref1973.sh [threads]
set -euo pipefail
H=yyz2-c31u02; B=/mnt/raid/smarton/fasth3-t1735; R=$B/t1973
D=/home/smarton/fasth3/data/t1973; T=/home/smarton/fasth3/tt-metal/tt-project/t1973; S=/home/smarton/fasth3/data/t1966
E="ssh -o BatchMode=yes"
$E $H "mkdir -p $R/t1966/a4 $R/t1966/p $R/t1966/f8"
rsync -a -e "$E" --include='*/' --include='*.npy' --exclude='*' $S/stage/a4/card $S/stage/a4/hyb $H:$R/t1966/a4/
rsync -a -e "$E" --include='*/' --include='*.npy' --exclude='*' $S/keep/plain4/card $S/keep/plain4/hyb $H:$R/t1966/p/
rsync -a -e "$E" --include='*.npy' --exclude='*' $S/stage/wav/ $H:$R/t1966/f8/
rsync -a -e "$E" $T/refwords1973.py $T/words1973.py $T/listref1973.tsv $D/voiceB-ref.wav $H:$R/
$E $H "cd $B && nice -n 19 venv/bin/python -I $R/refwords1973.py $R $R/listref1973.tsv $R/voiceB-ref.wav $R/out/ref.jsonl medium=$B/dl-whisper,base=$R/dl-whisper-base,tiny=$R/dl-whisper-tiny ${1:-4} > $R/out/ref.log 2>&1; tail -n 2 $R/out/ref.log | cut -c1-300"
rsync -a -e "$E" $H:$R/out/ref.jsonl $H:$R/out/ref.log $D/rows/
echo staged-ref-1973-done
