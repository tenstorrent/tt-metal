#!/bin/bash
# Task 1990: reads of job H's Mystic (v1tm025) 8+3 LCM sound, momo s42: md = as served (first pass's), mb = refine pass's sound.
set -eu
T=/home/smarton/fasth3/tt-metal/tt-project; O=/home/smarton/fasth3/data/t1990/out/h-my
bash $T/t1981/stage-read1981.sh t1990-rh 32000 \
  --pair momo-mystic83-a-then-b=my-md,my-mb \
  my-md=$O/audio-momo-md-s42.npy my-mb=$O/audio-momo-mb-s42.npy my-mo=$O/audio-momo-mo-s42.npy
R=/home/smarton/fasth3/data/t1981/reads/t1990-rh
python3 $T/t1981/tab1981.py $R/read.jsonl
