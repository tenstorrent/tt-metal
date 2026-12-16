#!/bin/bash
# Task 1990: reads of job F's raw sound (a = first pass's sound, b = refine pass's sound) for web 8+3, picker 4+3, split 3+2 (momo s42) and web 8+3 (hedgehog s44), task 1981's reader on yyz2-c31u02 CPUs.
set -eu
T=/home/smarton/fasth3/tt-metal/tt-project; O=/home/smarton/fasth3/data/t1990/out/v1t
bash $T/t1981/stage-read1981.sh t1990-r2 32000 \
  --pair momo-web83-a-then-b=web83-a-momo,web83-b-momo --pair hedge-web83-a-then-b=web83-a-hedge,web83-b-hedge \
  --pair momo-pick43-a-then-b=pick43-a-momo,pick43-b-momo --pair momo-split32-a-then-b=split32-a-momo,split32-b-momo \
  web83-a-momo=$O/audio-momo-wa-s42.npy web83-b-momo=$O/audio-momo-wb-s42.npy \
  web83-a-hedge=$O/audio-hedge-wa-s44.npy web83-b-hedge=$O/audio-hedge-wb-s44.npy \
  pick43-a-momo=$O/audio-momo-pa-s42.npy pick43-b-momo=$O/audio-momo-pb-s42.npy \
  split32-a-momo=$O/audio-momo-sa-s42.npy split32-b-momo=$O/audio-momo-sb-s42.npy
R=/home/smarton/fasth3/data/t1981/reads/t1990-r2
python3 $T/t1981/tab1981.py $R/read.jsonl
