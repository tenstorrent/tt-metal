#!/bin/bash
# Task 1638 (copy of t1623/run1623ops.sh, folder changed): the per-op replay of the fp32-arm dump on f201's host CPUs
# (never its device), nice 19, 24 threads. BLOCKS=0 or 24.
R=/home/smarton/fasth3-f201/t1638
export T1623_SITE=$R/site T1623_SRC=$R/src OMP_NUM_THREADS=24 MKL_NUM_THREADS=24
exec nice -n 19 /home/smarton/fasth3-f201/venv/bin/python "$R/ops1623.py" --root "$R" \
  --weights /home/smarton/fasth3-f201/models/flash/fl2va_bf16 --threads 24 --blocks "${BLOCKS:-0}"
