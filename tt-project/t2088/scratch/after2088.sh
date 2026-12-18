#!/bin/bash
# Task 2088: after job s4. Waits for the chain's done marker, then runs the sound read on the job's clips (sound2088.sh:
# reader on yyz2-c31u02's CPUs, listening copies hf8-split-<arm>-s<seed>-raw.wav), the contact sheets (frames 0, 17,
# 120, 242 of each clip) and the short table with the stop check (sum2088.py). No device use.
set -u
ROOT=/home/smarton/fasth3/tt-metal; K=/home/smarton/fasth3/data/t2082/kit; J=/home/smarton/fasth3/data/t2082/out/s4
O=/home/smarton/fasth3/data/t2080/sound/t2082/s4; O3=/home/smarton/fasth3/data/t2080/sound/t2082/s3
PY=$ROOT/python_env/bin/python; S=$ROOT/tt-project/t2088/scratch
until [ -e $K/chain2082-s4.done ]; do sleep 10; done
echo "chain exit $(cat $K/chain2082-s4.done) $(date +%H:%M:%S)"
ls $J/sound/hf8-swap-*-raw.wav > /dev/null 2>&1 || { echo "NO CLIPS in $J/sound"; exit 3; }
bash $S/sound2088.sh s4 hf8-swap; rc=$?
echo "sound rc=$rc $(date +%H:%M:%S)"
$ROOT/tt-project/harness/bin/fasth3-cpu $PY -I $ROOT/tt-project/t2082/scratch/look2082.py $J/frames $O/look hf8-swap || echo "LOOK FAILED"
L=$O/rows-s4-lines.jsonl; [ -s $L ] || L=-
$PY -I $S/sum2088.py $O/rows-s4.jsonl $O/sig/rows-signal.json $J/rows.jsonl $O3/rows-s3.jsonl /home/smarton/fasth3/data/t2082/out/s3/rows.jsonl $L > $O/SUM.txt || echo "SUM FAILED"
echo "SUM $O/SUM.txt $(date +%H:%M:%S)"
exit $rc
