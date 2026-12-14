#!/bin/bash
# vsbf16-1792.sh   (task 1792) ours (device, dense, 4 steps, text) against the authors' own code in bfloat16, per
# forward and final latent: the port's own distance with the precision matched. cmp1792.py on yyz2-c21u08, nice 19,
# 2 threads on CPUs 0-7,32-39 (the 6-step first + last render has 8-31). No device, nothing touches the render.
# Run: ttp lock --cpu yyz2-c21u08 -- bash tt-project/t1792/vsbf16-1792.sh
set -uo pipefail
A=yyz2-c21u08; TB=/mnt/raid/smarton/fasth3-t1792; D=/home/smarton/fasth3/data/flash-authors-ref/rows
timeout 280 ssh -n -o BatchMode=yes -o ConnectTimeout=20 $A "cd $TB && [ -e ref-text-s42-f4-bf16/DONE ] || { echo 'no DONE in ref-text-s42-f4-bf16'; exit 3; }
nice -n 19 taskset -c 0-7,32-39 env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 venv/bin/python -I cmp/cmp1792.py --dev dev-out/text4 --ref ref-text-s42-f4-bf16 --case text \
  --forwards 4 --arms dense --noise noise-text-s42 --out cmp/text4-vs-bf16-forwards.jsonl > cmp/text4-vs-bf16-forwards.txt 2>&1; rc=\$?
cat cmp/text4-vs-bf16-forwards.txt; echo \"cmp text4 vs bf16: rc \$rc\"; exit \$rc" > $D/text4-vs-bf16-forwards.txt 2>&1
rc=$?; echo "vsbf16 rc $rc"; exit $rc
