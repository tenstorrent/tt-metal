#!/bin/bash
# Task 1986: read the device's raw sound beside the authors' (after pass 2, the rows on record, and after pass 1, the stage the
# device keeps as served) with task 1981's reader as it is, on yyz2-c31u02 CPUs; then copy the pairs to the private folder.
set -eu
T=/home/smarton/fasth3/tt-metal/tt-project; B=/mnt/raid/smarton/fasth3-t1735; DEV=/home/smarton/fasth3/data/t1986/out/v1t/audio-p31-s42.npy
A2=erosmax-fast-authors-momo-s42; A1=erosmax-fast-authors-p1-momo-s42; DV=erosmax-fast-device-momo-s42; P=/home/smarton/fasth3/private/audio-same-noise
test -s $DEV
bash $T/t1981/stage-read1981.sh authors-erosmax-same 32000 \
  --pair erosmax-fast-authors-vs-device-momo-s42=$A2,$DV --pair erosmax-fast-authors-p1-vs-device-momo-s42=$A1,$DV \
  $A2=remote:$B/t1981/authors-erosmax-dec/$A2-denorm.npy $A1=remote:$B/t1986/authors-p1-dec/$A1-denorm.npy $DV=$DEV
R=/home/smarton/fasth3/data/t1981/reads/authors-erosmax-same
mkdir -p $P; cp -p $R/pairs/*.wav $P/; cp -p $R/read.jsonl $P/rows.jsonl
python3 $T/t1981/tab1981.py $R/read.jsonl
grep '^PAIR ' $R/read.log | cut -c1-300; ls $P
