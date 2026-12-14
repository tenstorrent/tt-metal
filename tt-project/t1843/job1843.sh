#!/bin/bash
# job1843.sh MODE: on yyz2-d30u08, task 1843 (FastH3): the authors' HyperFlow Flash code on host CPUs, text case
# (cafe prompt), seed 42, 107 frames at 1344x768, start noise from the files task 1792 made with our tree's noise call.
#   setup   venv (uv), hash check of the lane's weights, model links
#   bf16    the 6-step control with --transformer-dtype bfloat16 (CPUs 8-31, 24 threads), block outputs of forwards 1-2 kept
#   blocks  float32, forwards 1 and 2 only, block outputs kept (CPUs 32-55, 24 threads); ends after forward 2
# No chip access. Nice 19. An empty file named stop in this folder pauses a render between two forwards (exit 75).
set -uo pipefail
MODE=${1:?setup, bf16 or blocks}
T=$(cd "$(dirname "$0")/.." && pwd); L=/mnt/raid/smarton/fasth3-d30u08
export PATH=/usr/local/bin:/usr/bin:/bin
say() { echo "[job1843 $MODE $(date -u +%FT%TZ)] $*"; }
case $T in /mnt/raid/smarton/fasth3-t1843) ;; *) say "STOP: this is $T, not the task's folder"; exit 3 ;; esac
mkdir -p $T/home $T/run $T/model; cd $T/run
if [ "$MODE" = setup ]; then
  (cd $T && grep -v __pycache__ MANIFEST.sha256 | nice -n 19 sha256sum -c --quiet -) || { say "STOP: the staged files differ from MANIFEST.sha256"; exit 3; }
  M=$L/models/minimax-h3; W=$L/models/flash
  grep -v hyperflow_h3_flash_int8.py $T/bin/SHA256SUMS.fl2va_bf16 > $T/SHA256SUMS.fl2va_bf16.used
  ( (cd $M && nice -n 19 sha256sum -c --quiet $T/bin/SHA256SUMS.h3-parts) > $T/hash-h3.log 2>&1; echo $? > $T/hash-h3.rc ) &
  ( (cd $W && nice -n 19 sha256sum -c --quiet $T/SHA256SUMS.fl2va_bf16.used) > $T/hash-flash.log 2>&1; echo $? > $T/hash-flash.rc ) &
  if [ ! -e $T/venv.ok ]; then
    UV=$(command -v uv || true); [ -n "$UV" ] || { say "STOP: no uv on this box"; exit 4; }
    export UV_CACHE_DIR=$T/uv-cache UV_PYTHON_INSTALL_DIR=$T/uv-python; rm -rf $T/venv
    PYV=3.10; [ -x /usr/bin/python3.10 ] && PYV=/usr/bin/python3.10
    nice -n 19 $UV venv --python $PYV $T/venv && nice -n 19 $UV pip install --python $T/venv/bin/python \
      --no-deps --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu \
      -r $T/bin/requirements-ref.txt || { say "STOP: the venv build (uv) failed"; exit 4; }
    touch $T/venv.ok
  fi
  wait
  [ "$(cat $T/hash-h3.rc)" = 0 ] || { say "STOP: the lane's MiniMax-H3 parts differ from the list (hash-h3.log)"; exit 5; }
  [ "$(cat $T/hash-flash.rc)" = 0 ] || { say "STOP: the lane's fl2va_bf16 differs from the list (hash-flash.log)"; exit 5; }
  say "weights: the lane's copies hash to the lists ($(grep -c . $T/bin/SHA256SUMS.h3-parts) + $(grep -c . $T/SHA256SUMS.fl2va_bf16.used) files)"
  for c in audio_scheduler audio_vae processor scheduler tokenizer vae model_index.json; do ln -sfn $M/$c $T/model/$c; done
  cp $T/bin/modular_model_index.json $T/model/
  ln -sfn $W/fl2va_bf16 $T/weights
  echo "model=$M weights=$W/fl2va_bf16" > $T/setup.ok
  say "setup ok; cpu flags: $(grep -m1 -o -w -e avx512_bf16 -e amx_bf16 -e avx512f /proc/cpuinfo | sort -u | tr '\n' ' ')"
  exit 0
fi
[ -e $T/setup.ok ] || { say "STOP: setup has not passed"; exit 3; }
case $MODE in
  bf16) OUT=$T/ref-text-s42-bf16; CPUS=${CPUS:-8-31}; DT=bfloat16; export BLK1843_FORWARDS=${BLK1843_FORWARDS:-2} BLK1843_STOP_AFTER=0 ;;
  blocks) OUT=$T/blk-text-s42-fp32; CPUS=${CPUS:-32-55}; DT=float32; export BLK1843_FORWARDS=2 BLK1843_STOP_AFTER=2 ;;
  *) say "STOP: mode $MODE"; exit 2 ;;
esac
THREADS=${THREADS:-24}; mkdir -p $OUT
[ -e $OUT/DONE ] && { say "already done"; exit 0; }
[ -e $OUT/text-state.pt ] || cp $T/seed/text/text-state.* $OUT/
avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
[ "$avail" -ge 150 ] || { say "STOP: only ${avail} GB of memory available, the render needs 150"; exit 6; }
echo $$ > $OUT/pid; hostname -s > $OUT/node
[ -e $T/stop ] && [ ! -s $T/stop ] && { say "an empty stop file is here (an owner's pause): not starting"; exit 75; }
rm -f $T/stop
echo "task 1843 (FastH3): CPU-only render ($MODE), CPUs $CPUS, $THREADS threads, nice 19, pid $$, since $(date -u +%FT%TZ). To pause it: touch $T/stop" > $T/CLAIM-$MODE.txt
say "render: $DT, CPUs $CPUS, $THREADS threads, nice 19, ${avail} GB available; saved forwards: $(ls $OUT/forward??.pt 2>/dev/null | wc -l)"
exec nice -n 19 taskset -c $CPUS env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
  HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 BLK1843_FORWARDS=$BLK1843_FORWARDS BLK1843_STOP_AFTER=$BLK1843_STOP_AFTER \
  BLK1843_SUB=${BLK1843_SUB:-all} \
  $T/venv/bin/python -I $T/bin1843/blk1843.py flash --steps 6 --out $OUT \
  --prompt-file $T/in/st1-prompt.txt --seed 42 --height 768 --width 1344 --num-frames 107 --lift-min-duration \
  --hyperflow-src $T/src-flash/repo/src --model $T/model --weights $T/weights \
  --threads $THREADS --noise-dir $T/noise-text-s42 --transformer-dtype $DT --block-progress 4 --yield-cmd "cat $T/stop"
