#!/bin/bash
# Task 1990: reads of job 137's raw sound (a = first pass's sound, b = refine pass's sound) with task 1981's reader, on yyz2-c31u02 CPUs.
set -eu
T=/home/smarton/fasth3/tt-metal/tt-project; B=/mnt/raid/smarton/fasth3-t1735; O=/home/smarton/fasth3/data/t1990/out/v1t
A2=erosmax-fast-authors-momo-s42; A1=erosmax-fast-authors-p1-momo-s42
bash $T/t1981/stage-read1981.sh t1990-r1 32000 \
  --pair momo-fast-authors-final-then-b=$A2,fast-b-momo --pair momo-fast-a-then-b=fast-a-momo,fast-b-momo \
  --pair hedge-fast-a-then-b=fast-a-hedge,fast-b-hedge --pair momo-web83-a-then-b=web83-a-momo,web83-b-momo \
  --pair momo-pick43-a-then-b=pick43-a-momo,pick43-b-momo --pair momo-split32-a-then-b=split32-a-momo,split32-b-momo \
  $A2=remote:$B/t1981/authors-erosmax-dec/$A2-denorm.npy $A1=remote:$B/t1986/authors-p1-dec/$A1-denorm.npy \
  fast-a-momo=$O/audio-momo-a-s42.npy fast-b-momo=$O/audio-momo-b-s42.npy fast-a2-momo=$O/audio-momo-a2-s42.npy \
  fast-a-hedge=$O/audio-hedge-a-s44.npy fast-b-hedge=$O/audio-hedge-b-s44.npy \
  web83-a-momo=$O/audio-momo-wa-s42.npy web83-b-momo=$O/audio-momo-wb-s42.npy \
  pick43-a-momo=$O/audio-momo-pa-s42.npy pick43-b-momo=$O/audio-momo-pb-s42.npy \
  split32-a-momo=$O/audio-momo-sa-s42.npy split32-b-momo=$O/audio-momo-sb-s42.npy
R=/home/smarton/fasth3/data/t1981/reads/t1990-r1
python3 $T/t1981/tab1981.py $R/read.jsonl
