#!/bin/bash
# cpu1577.sh: task 1577, step 2. ONE forward (forward 0) of the authors' Flash code on blx04's CPUs with the transformer in
# float32, from the start noise and text state of the float32 reference of task 1446 (4 s hedgehog ex4, 107 frames,
# 1344x768, seed 42), keeping under $OUT/blocks what enters the block list, every block's output and four points inside
# each block (ref1577.py --block-dump). The rig stops (exit 75) before forward 1: 75 is this script's success.
# cpu1577.sh [dry]
# Run as: ttp detach cpu1577 --cores 8 -- env FASTH3_CPU_THREAD_CAP=8 tt-project/harness/bin/fasth3-cpu bash tt-project/t1577/cpu1577.sh
MODE=${1:-}
P=/home/smarton/fasth3/tt-metal/tt-project; S=/home/smarton/fasth3/data/t1446/stage-bean/yyz2-c28u02/fasth3-ref1446
R=/home/smarton/fasth3/data/t1577; OUT=$R/f32-f0
mkdir -p $OUT $R/home || exit 3
[ -e $OUT/text-state.pt ] || cp $S/ref-s42/text-state.pt $OUT/text-state.pt || exit 3
T=${OMP_NUM_THREADS:-4}; [ "$T" -le 8 ] || T=8
EXTRA=(--yield-cmd true --transformer-dtype float32 --block-progress 4 --block-dump); [ "$MODE" != dry ] || EXTRA=(--dry --transformer-dtype float32)
env -i PATH=/usr/bin:/bin HOME=$R/home LANG=C.UTF-8 OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T \
  /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I $P/t1577/ref1577.py flash --out $OUT \
  --prompt-file $S/in/ex4-prompt.txt --image $S/in/ex4-first.png --seed 42 --height 768 --width 1344 --num-frames 107 --lift-min-duration \
  --hyperflow-src /home/smarton/fasth3/data/t1446/src-gh-flash/repo/src --model /home/smarton/models/minimax-h3 \
  --weights /home/smarton/fasth3/data/flash/fl2va_bf16 --threads $T --noise-dir $S/noise-s42 "${EXTRA[@]}" >> $OUT/run.log 2>&1
rc=$?
if [ "$MODE" = dry ]; then tail -5 $OUT/run.log; exit $rc; fi
if [ $rc = 75 ] && [ -e $OUT/forward00.pt ] && [ -e $OUT/blocks/block49.pt -o -e $OUT/blocks/block48.pt ]; then
  echo "CPU1577 forward 0 in float32 with its blocks is on disk: $OUT/blocks"; exit 0; fi
echo "CPU1577 failed rc=$rc"; tail -20 $OUT/run.log; exit 6
