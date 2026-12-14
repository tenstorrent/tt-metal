#!/bin/bash
# run1876.sh fp32|bf16: on yyz2-d26u08, task 1876's authors'-side run of FORWARD 1 ONLY (blk1876.py = ref1770.py arm
# r3, PEFT adapter unmerged, with per-block dumps into out-<arm>/blocks-f1). It is task 1825's launch line without
# --fold-device, plus --dtype and --ref-forward. fp32: CPUs 0-7,32-39; bf16: CPUs 40-55; 16 threads, nice 19.
# Waits (at most 60 min) for the fetched weights and prep.ok. Ends 0 with out-<arm>/DONE-f1.
set -uo pipefail
T=/home/smarton/fasth3-t1876; A=${1:-}; cd $T || exit 3
case $A in fp32) CPUS=0-7,32-39 ;; bf16) CPUS=40-55 ;; *) echo "usage: run1876.sh fp32|bf16"; exit 2 ;; esac
case $(hostname -s) in *d26u08) ;; *) echo "STOP: this script is for yyz2-d26u08"; exit 3 ;; esac
THREADS=16; PY=$T/venv/bin/python; LX=minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors; O=$T/out-$A
say() { echo "[run1876 $A $(date -u +%FT%TZ)] $*"; }
n=0; until [ -e model/transformer.ok ] && [ -e lx/adapter.ok ] && [ -e prep.ok ] && [ -s bin/blk1876.py ]; do
  n=$((n + 1)); [ $n -gt 360 ] && { say "STOP: weights or prep not here after 60 min"; exit 6; }; sleep 10; done
mkdir -p $O $T/empty
[ -e $O/forward00.pt ] && { say "STOP: $O/forward00.pt exists (it would be replayed, no block would run): move $O away"; exit 7; }
[ -e $O/text-state.pt ] || cp in/text-state.pt $O/text-state.pt
free=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
[ "$free" -ge 170 ] || { say "STOP: $free GB of memory available, under 170"; exit 8; }
say "start: CPUs $CPUS, $THREADS threads, $free GB available, pid $$"
exec nice -n 19 taskset -c $CPUS env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=$THREADS \
  MKL_NUM_THREADS=$THREADS GLIBC_TUNABLES=glibc.malloc.hugetlb=1 TTP_TASK=1876 $PY -I -B $T/bin/blk1876.py r3 --out $O \
  --prompt-file $T/in/ex4-prompt.txt --hyperflow-src $T/empty --model $T/model --weights $T/lx/$LX \
  --image $T/in/ex4-first.png --seed 44 --height 768 --width 1344 --num-frames 107 --lift-min-duration \
  --threads $THREADS --noise-dir $T/in/noise-s44 --lx-shift 6.0 --dtype $A \
  --ref-forward fp32arm=$T/in/ref1825/fp32/forward00.pt --ref-forward foldarm=$T/in/ref1825/fold/forward00.pt
