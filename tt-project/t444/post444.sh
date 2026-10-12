#!/bin/bash
# t444 post-processing on g15blx02 (no device): waits for the chain's rc file, then per seed PCC/PSNR + stills
# (../t435/cmp435.py) and per-clip VBench (vb444.py, niced, 5 at a time). Writes RESULTS.txt; last line T444_POST_DONE <rc>.
set -eo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)/tt-project/t444"
RC=${1:?chain rc file}; R=RESULTS.txt; PY=../../python_env/bin/python
trap 'echo "T444_POST_DONE $? $(date -u "+%F %T") UTC" >> $R' EXIT
while [ ! -s "$RC" ]; do sleep 60; done
echo "chain rc $(cat $RC)" > $R
f() { case $1 in 0) echo out/$2/ltx_av_fast_1920x1088_2.mp4;; *) echo out/$2/ltx_av_fast_1920x1088_100$1.mp4;; esac; }
ls out/*/ >> $R 2>&1 || true
for s in 0 1 2 3 4; do
  for p in "bf8nf bf16nf" "bf16 bf16nf" "bf8nf bf16"; do
    set -- $p; a=$(f $s $1); b=$(f $s $2)
    [ -e $a ] && [ -e $b ] && { nice $PY ../t435/cmp435.py $a $b ${1}_vs_${2}_s$s >> $R 2>&1 || echo "cmp $1 $2 s$s failed" >> $R; }
  done
done
mkdir -p vb; pids=()
for N in bf8nf bf16nf bf16; do for s in 0 1 2 3 4; do
  a=$(f $s $N); [ -e $a ] || continue
  nice -n 15 $PY vb444.py $a ${N}_s$s > vb/${N}_s$s.log 2>&1 & pids+=($!)
  [ ${#pids[@]} -ge 5 ] && { wait ${pids[0]} || true; pids=("${pids[@]:1}"); }
done; done
for p in "${pids[@]}"; do wait $p || true; done
grep -h '^VB ' vb/*.log >> $R || echo "no VBench lines" >> $R
