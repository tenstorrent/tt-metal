#!/bin/bash
# job1792.sh CASE: on yyz2-c21u08, the authors' HyperFlow Flash code on host CPUs for task 1792 (float32, dense
# attention as they ship it, 6 forwards, 107 frames at 1344x768, seed 42, start noise from files made with our
# device tree's own noise call). CASE is text (the cafe prompt alone) or fl (hedgehog start + last pictures, plain
# prompt). No chip access. Each forward's state is saved (forwardNN.pt), so a rerun resumes after the last saved one.
# An owner pauses it with an empty file named stop in this folder: the render leaves between two forwards (exit 75).
set -uo pipefail
C=${1:?text or fl}
T=$(cd "$(dirname "$0")/.." && pwd); STEPS=${STEPS:-6}; SFX=; [ "$STEPS" = 6 ] || SFX=-f$STEPS
# DTYPE=bfloat16 (run 7165): the authors' code in the number format they ship and load, as a control beside float32.
DT=${DTYPE:-float32}; case $DT in float32) ;; bfloat16) SFX=$SFX-bf16 ;; *) echo "DTYPE $DT is not float32 or bfloat16"; exit 2 ;; esac
OUT=$T/ref-$C-s42$SFX; CPUS=${CPUS:-8-31}; THREADS=${THREADS:-24}
L=${LANE:-/mnt/raid/smarton/fasth3-c21u08}   # the device lane's folder: its weights are read, never written
export PATH=/usr/local/bin:/usr/bin:/bin
say() { echo "[job1792 $C $(date -u +%FT%TZ)] $*"; }
case $T in /mnt/raid/smarton/fasth3-t1792) ;; *) say "STOP: this is $T, not the task's folder"; exit 3 ;; esac
case $C in
  text) PROMPT=$T/in/st1-prompt.txt; PICS="" ;;
  fl) PROMPT=$T/in/ex4-prompt.txt; PICS="--image $T/in/first.png --last-image $T/in/last.png" ;;
  *) say "STOP: case $C is not text or fl"; exit 2 ;;
esac
# A line CASE:STEPS in the file defer puts that render off: nothing runs, exit 0, the queue goes on to its next
# render (order of 17:46 PST 12-13: the 4-step renders before the 6-step first + last one; tail1792.sh runs it last).
if [ -e $T/defer ] && grep -qx "$C:$STEPS" $T/defer; then say "deferred by $T/defer: $C f$STEPS does not run now"; exit 0; fi
PARTS="audio_scheduler audio_vae processor scheduler tokenizer vae"
mkdir -p $T/home $T/run $T/model $OUT; cd $T/run
if [ ! -e $T/setup.ok ]; then
  (cd $T && nice -n 19 sha256sum -c --quiet MANIFEST.sha256) || { say "STOP: the staged files differ from MANIFEST.sha256"; exit 3; }
  if [ ! -e $T/venv.ok ]; then
    UV=$(command -v uv || true); [ -n "$UV" ] || { say "STOP: no uv on this box"; exit 4; }
    export UV_CACHE_DIR=$T/uv-cache UV_PYTHON_INSTALL_DIR=$T/uv-python; rm -rf $T/venv
    PYV=3.10; [ -x /usr/bin/python3.10 ] && PYV=/usr/bin/python3.10
    nice -n 19 $UV venv --python $PYV $T/venv && nice -n 19 $UV pip install --python $T/venv/bin/python \
      --no-deps --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu \
      -r $T/bin/requirements-ref.txt || { say "STOP: the venv build (uv) failed"; exit 4; }
    touch $T/venv.ok
  fi
  M=$L/models/minimax-h3; W=$L/models/flash
  (cd $M && nice -n 19 sha256sum -c --quiet $T/bin/SHA256SUMS.h3-parts) > $T/hash-h3.log 2>&1 \
    || { say "STOP: the lane's MiniMax-H3 parts differ from the list (hash-h3.log)"; exit 5; }
  # hyperflow_h3_flash_int8.py (the INT8 loader, not used by this render) is in the list but in none of our copies
  grep -v hyperflow_h3_flash_int8.py $T/bin/SHA256SUMS.fl2va_bf16 > $T/SHA256SUMS.fl2va_bf16.used
  (cd $W && nice -n 19 sha256sum -c --quiet $T/SHA256SUMS.fl2va_bf16.used) > $T/hash-flash.log 2>&1 \
    || { say "STOP: the lane's fl2va_bf16 differs from the list (hash-flash.log)"; exit 5; }
  say "weights: the lane's copies hash to the lists ($(grep -c . $T/bin/SHA256SUMS.h3-parts) + $(grep -c . $T/SHA256SUMS.fl2va_bf16.used) files)"
  for c in $PARTS model_index.json; do ln -sfn $M/$c $T/model/$c; done
  cp $T/bin/modular_model_index.json $T/model/
  ln -sfn $W/fl2va_bf16 $T/weights
  echo "model=$M weights=$W/fl2va_bf16" > $T/setup.ok
fi
[ -e $OUT/DONE ] && { say "already done"; exit 0; }
[ -e $OUT/text-state.pt ] || cp $T/seed/$C/text-state.* $OUT/
avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
[ "$avail" -ge 150 ] || { say "STOP: only ${avail} GB of memory available, the render needs 150"; exit 6; }
echo $$ > $OUT/pid; hostname -s > $OUT/node
[ -e $T/stop ] && [ ! -s $T/stop ] && { say "an empty stop file is here (an owner's pause): not starting"; exit 75; }
rm -f $T/stop
# A non-empty file stay (it names Quad's note) is Quad's word that this CPU-only render may run beside its chip test:
# the guard then only logs chip holders. Never written without that word.
[ -s $T/stay ] && { export CHIP_STOP=0; say "stay: $(head -c 120 $T/stay)"; }
echo "task 1792 (FastH3): CPU-only render ($C), CPUs $CPUS, $THREADS threads, nice 19, pid $$, since $(date -u +%FT%TZ). To pause it: touch $T/stop" > $T/CLAIM.txt
setsid nohup env CHIP_STOP=${CHIP_STOP:-1} bash $T/bin/guard1792.sh $$ > $T/guard-$C.log 2>&1 < /dev/null &
say "render: $DT, $STEPS forwards, CPUs $CPUS, $THREADS threads, nice 19, ${avail} GB available; saved forwards: $(ls $OUT/forward??.pt 2>/dev/null | wc -l)"
exec nice -n 19 taskset -c $CPUS env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
  HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
  $T/venv/bin/python -I $T/bin/ref1517.py flash --steps $STEPS --out $OUT \
  --prompt-file $PROMPT $PICS --seed 42 --height 768 --width 1344 --num-frames 107 --lift-min-duration \
  --hyperflow-src $T/src-flash/repo/src --model $T/model --weights $T/weights \
  --threads $THREADS --noise-dir $T/noise-$C-s42 --transformer-dtype $DT --block-progress 4 --yield-cmd "cat $T/stop"
