#!/bin/bash
# Task 1623 Step C replay on f201's host CPUs (no device): nice 19, 24 threads.
R=/home/smarton/fasth3-f201/t1623
cd "$R" || exit 1
mkdir -p out; echo $$ > out/run.pid
export T1623_SITE=$R/site T1623_SRC=$R/src OMP_NUM_THREADS=24 MKL_NUM_THREADS=24
exec nice -n 19 /home/smarton/fasth3-f201/venv/bin/python "$R/ops1623.py" --root "$R" \
  --weights /home/smarton/fasth3-f201/models/flash/fl2va_bf16 --threads 24 --blocks "${BLOCKS:-0}"
