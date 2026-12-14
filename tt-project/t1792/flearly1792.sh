#!/bin/bash
# flearly1792.sh   (task 1792) one partial per-forward compare of the 6-step first + last case against the forwards
# the authors' fp32 run on yyz2-c21u08 has saved so far. CPU only, nice 19, 2 threads on CPUs 0-7,32-39; no device, no signal.
# Waits up to 5 min for the box's cpu lock, then runs without it (update 21:20 PST 12-13). Writes rows/fl-early-forwards.txt.
R=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data/flash-authors-ref; TTP=$R/tt-project/harness/bin/ttp
A=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-t1792
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=12"
say() { echo "flearly1792 $(TZ=America/Los_Angeles date +%H:%M:%S) PST: $*"; }
locked() { local b=$1; shift; $TTP lock --cpu --timeout 300 $b -- "$@"; local rc=$?; [ $rc = 75 ] || return $rc; say "the lock of $b was busy for 5 min: without the lock (update 21:20 PST): CPU-only compare" >&2; "$@"; }
locked $A timeout 280 $SSH $A "cd $T && ls ref-fl-s42/forward??.pt | wc -l && tail -1 ref-fl-s42/progress.jsonl
nice -n 19 taskset -c 0-7,32-39 env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 venv/bin/python -I cmp/cmp1792.py --dev dev-out/fl --ref ref-fl-s42 --case fl \
  --forwards 6 --arms dense,t2,nv --noise noise-fl-s42 --out cmp/fl-early-forwards.jsonl > cmp/fl-early-forwards.txt 2>&1; rc=\$?
cat cmp/fl-early-forwards.txt; echo \"cmp fl early: rc \$rc\"; exit \$rc" > $D/rows/fl-early-forwards.txt.new 2>&1; rc=$?
if grep -q "^cmp fl early: rc" $D/rows/fl-early-forwards.txt.new; then mv $D/rows/fl-early-forwards.txt.new $D/rows/fl-early-forwards.txt; fi
say "rc $rc"; exit $rc
