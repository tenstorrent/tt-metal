#!/bin/bash
# t444: rerun per-clip VBench for the arms the 04:44 PDT reboot cut off (bf16nf, bf16), 10 at a time.
# Appends VB lines to vb/RESTART.txt; last line T444_VB_DONE <rc>.
set -eo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)/tt-project/t444"
PY=../../python_env/bin/python; R=vb/RESTART.txt
trap 'echo "T444_VB_DONE $? $(date -u "+%F %T") UTC" >> $R' EXIT
f() { case $1 in 0) echo out/$2/ltx_av_fast_1920x1088_2.mp4;; *) echo out/$2/ltx_av_fast_1920x1088_100$1.mp4;; esac; }
pids=()
for N in bf16nf bf16; do for s in 0 1 2 3 4; do
  a=$(f $s $N); [ -e $a ] || continue
  nice -n 15 $PY vb444.py $a ${N}_s$s > vb/${N}_s$s.log 2>&1 & pids+=($!)
  [ ${#pids[@]} -ge 10 ] && { wait ${pids[0]} || true; pids=("${pids[@]:1}"); }
done; done
for p in "${pids[@]}"; do wait $p || true; done
grep -h '^VB ' vb/*.log >> $R || echo "no VBench lines" >> $R
