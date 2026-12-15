#!/bin/bash
# Task 1923: the rounding-to-nearest sharpen (variant g2-c25 of sharp1923.py) for arm a, seeds 42 and 44, then the
# detail and knit rows of all variants again. Project host, CPU, under fasth3-cpu.   conv1923.sh <data folder> <picture>
set -u
D=$1; PIC=$2
python_env/bin/python tt-project/t1923/sharp1923.py "$D/clips" "$D/sharp" a-s42 a-s44 || exit 1
ttp progress report result --key t1923-conv "g2-c25 rows in sharp.jsonl" >/dev/null 2>&1
rm -f "$D/clips/first_frames_sharp.jsonl"
exec tt-project/t1923/soft1923.sh "$D/clips" "$D/sharp" "$D/tools" "$PIC"
