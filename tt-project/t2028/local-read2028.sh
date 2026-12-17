#!/bin/bash
# Task 2028: the reader on the project host (blx04) when yyz2-c31u02 has no route: the rows that need no speech
# recogniser (loudness, peak, full-scale samples, side against mid, noise floor, bands), one process at nice 19 through fasth3-cpu.
# bash local-read2028.sh <name> <rate> <label>=<file.npy|file.wav>...   Same result layout as stage-read2028.sh; no words.
set -eu
N=$1; RATE=$2; shift 2
R=/home/smarton/fasth3/tt-metal; K=$R/tt-project/t2028; D=/home/smarton/fasth3/data/t2028/reads/$N
mkdir -p $D
rc=0
timeout ${READ2028_TIMEOUT:-200} $R/tt-project/harness/bin/fasth3-cpu $R/python_env/bin/python -I $K/read2028.py $D $RATE --asr none "$@" > $D/read.log 2>&1 || rc=$?
echo rc=$rc >> $D/read.log
echo "local-read $N: $(grep -c '^ROW ' $D/read.log) rows (no words: the recogniser host has no route)"
