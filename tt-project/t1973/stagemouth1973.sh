#!/bin/bash
# Task 1973: copy the hybrid voice clips (job 033 of task 1964, job 049 of task 1966; read only there) to
# yyz2-c31u02 and read the mouth motion there on its host CPUs (no device). bash stagemouth1973.sh
set -euo pipefail
H=yyz2-c31u02; B=/mnt/raid/smarton/fasth3-t1735; R=$B/t1973
D=/home/smarton/fasth3/data/t1973; T=/home/smarton/fasth3/tt-metal/tt-project/t1973
mkdir -p $D/vid $D/rows
cp -n /home/smarton/fasth3/data/t1964/out/pj/voice8/clip-*.mp4 /home/smarton/fasth3/data/t1966/out/a4/hybrid-voice4/clip-long-f4-s4?.mp4 $D/vid/
ssh -o BatchMode=yes $H "mkdir -p $R/vid $R/out"
rsync -a $D/vid/clip-*.mp4 $H:$R/vid/
rsync -a $T/mouth1973.py $H:$R/
ssh -o BatchMode=yes $H "cd $B && nice -n 19 venv/bin/python -I $R/mouth1973.py $R/vid $R/out/mouth.jsonl"
rsync -a $H:$R/out/mouth.jsonl $D/rows/
echo staged-mouth-1973-done
