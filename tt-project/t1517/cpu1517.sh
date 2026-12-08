#!/bin/bash
# cpu1517.sh: task 1517, step 3a. ONE forward of the authors' Flash code on blx04's CPUs with the transformer in bfloat16
# (the authors' own number format), from the same start noise and text state as the float32 reference of task 1446.
# cpu1517.sh <forward index K, 0-5> [dry]
# K=0: the input is the start noise. K>0: forward00..forward(K-1).pt of the float32 reference are copied in and replayed, so
# forward K starts from the reference's own latent. The rig stops (exit 75) before forward K+1: 75 is this script's success.
# Run as: ttp detach cpu1517 --cores 8 -- env FASTH3_CPU_THREAD_CAP=8 tt-project/harness/bin/fasth3-cpu bash tt-project/t1517/cpu1517.sh 0
K=${1:?forward index}; MODE=${2:-}
P=/home/smarton/fasth3/tt-metal/tt-project; S=/home/smarton/fasth3/data/t1446/stage-bean/yyz2-c28u02/fasth3-ref1446
REF=/home/smarton/fasth3/data/t1446/ref-yyz2-c28u02-s42; R=/home/smarton/fasth3/data/t1517; OUT=$R/bf16-f$K
mkdir -p $OUT $R/home || exit 3
[ -e $OUT/text-state.pt ] || cp $S/ref-s42/text-state.pt $OUT/text-state.pt || exit 3
i=0; while [ $i -lt $K ]; do f=$(printf 'forward%02d.pt' $i); [ -e $OUT/$f ] || cp $REF/$f $OUT/$f || exit 3; i=$((i + 1)); done
T=${OMP_NUM_THREADS:-4}; [ "$T" -le 8 ] || T=8
EXTRA=(--yield-cmd true --transformer-dtype bfloat16 --block-progress 4); [ "$MODE" != dry ] || EXTRA=(--dry --transformer-dtype bfloat16)
env -i PATH=/usr/bin:/bin HOME=$R/home LANG=C.UTF-8 OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T \
  /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I $P/t1517/ref1517.py flash --out $OUT \
  --prompt-file $S/in/ex4-prompt.txt --image $S/in/ex4-first.png --seed 42 --height 768 --width 1344 --num-frames 107 --lift-min-duration \
  --hyperflow-src /home/smarton/fasth3/data/t1446/src-gh-flash/repo/src --model /home/smarton/models/minimax-h3 \
  --weights /home/smarton/fasth3/data/flash/fl2va_bf16 --threads $T --noise-dir $S/noise-s42 "${EXTRA[@]}" >> $OUT/run.log 2>&1
rc=$?
f=$(printf 'forward%02d.pt' $K)
if [ "$MODE" = dry ]; then tail -5 $OUT/run.log; exit $rc; fi
if [ $rc = 75 ] && [ -e $OUT/$f ]; then echo "CPU1517 forward $K in bfloat16 is on disk: $OUT/$f"; exit 0; fi
echo "CPU1517 failed rc=$rc"; tail -20 $OUT/run.log; exit 6
