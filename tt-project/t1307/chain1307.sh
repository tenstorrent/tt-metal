#!/usr/bin/env bash
# Task 1307: the host decoder passes one after another, then the read by RULE-DECODER.txt after each pass.
# CPU only, 2 threads, through fasth3-cpu (CPUs 16-23, nice 19, one process at a time). No device, no time figure.
# Before each pass at least 200 GB of memory must be available, else it waits. A rerun resumes each arm.
set -u
cd /home/smarton/fasth3/tt-metal
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
OUT=/home/smarton/fasth3/data/t1307
for arms in C0,HB M1,M2 HBs,HB2; do
  while :; do
    avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
    [ "$avail" -ge 200 ] && break
    echo "memory available ${avail} GB, under 200 GB: waiting"
    sleep 120
  done
  echo "pass $arms: memory available ${avail} GB"
  FASTH3_CPU_THREADS=2 tt-project/harness/bin/fasth3-cpu "$PY" -I tt-project/t1307/dec1307.py "$OUT" "$arms" || { echo "pass $arms failed"; exit 1; }
  FASTH3_CPU_THREADS=2 tt-project/harness/bin/fasth3-cpu "$PY" -I tt-project/t1307/post1307.py "$OUT" > "$OUT/post-after-${arms/,/-}.log" 2>&1 || echo "read after pass $arms failed (see its log)"
  echo "pass $arms kept and read"
done
echo "chain1307 done"
