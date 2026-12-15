#!/bin/bash
# job1895a.sh SCENE SEED: on a shared box, one authors' reference render of task 1895: the authors' HyperFlow Flash
# code (source dc67ea77) on host CPUs, float32, dense attention as they ship it, fl2va_bf16 weights, 6 forwards,
# 243 frames at 1344x768, first + last picture, no voice, start noise from files made with our device tree's own
# noise call for SEED. Render line of tt-project/t1792/job1792.sh (ref1517.py). No chip access, no token.
# Each forward's state is saved (forwardNN.pt), so a rerun resumes after the last saved one. An owner pauses it with
# an empty file named stop in this folder: the render leaves between two forwards (exit 75).
# `job1895a.sh setup` runs the set-up only (hash checks, links; with BUILD=1 in box.env also the venv build with uv).
# Run 7447: THREADS up to 40 (a box with one render and low load), the set-up under a lock (two jobs may start together).
# Run 7711 (order 6367): LOOP_THREADS (0 to 40, default 0 = THREADS): the thread count from the first transformer
# forward on; THREADS stays the one the saved states were made with, so a render can take more cores between blocks.
# Env: CPUS (cpu list, required), THREADS (1 to 40, default 24), WAIT_MIN (minutes to wait for CPUS to be free of
# our other renders, default 0: stop at once). The box's paths are read from box.env (venv, source, parts, weights).
set -uo pipefail
S=${1:?scene: ex4, ex2 or ex5 (or setup)}; K=${2:-45}
T=$(cd "$(dirname "$0")/.." && pwd); THREADS=${THREADS:-24}; LOOP_THREADS=${LOOP_THREADS:-0}; WAIT_MIN=${WAIT_MIN:-0}
export PATH=/usr/local/bin:/usr/bin:/bin
say() { echo "[job1895a $S s$K $(date -u +%FT%TZ)] $*"; }
case $T in /mnt/raid/smarton/fasth3-t1895) ;; *) say "STOP: this is $T, not the task's folder"; exit 3 ;; esac
case $S in ex4|ex2|ex5|setup) ;; *) say "STOP: scene $S is not ex4, ex2 or ex5"; exit 2 ;; esac
case $K in 45|46) ;; *) say "STOP: seed $K is not 45 or 46"; exit 2 ;; esac
[ $S = setup ] || [ -n "${CPUS:-}" ] || { say "STOP: CPUS is not set"; exit 2; }
[ "$THREADS" -ge 1 ] && [ "$THREADS" -le 40 ] || { say "STOP: THREADS $THREADS is not 1 to 40"; exit 2; }
[ "$LOOP_THREADS" -ge 0 ] && [ "$LOOP_THREADS" -le 40 ] || { say "STOP: LOOP_THREADS $LOOP_THREADS is not 0 to 40"; exit 2; }
. $T/box.env   # VENV SRC SRCC M W MAXLOAD ONE, and BUILD PARTLINK where the box has no venv of ours
OUT=$T/ref-$S-s$K
PARTS="audio_scheduler audio_vae processor scheduler tokenizer vae"
mkdir -p $T/home $T/run $T/model; cd $T/run
exec 9> $T/setup.lock; flock 9
if [ ! -e $T/setup.ok ]; then
  (cd $T && nice -n 19 sha256sum -c --quiet MANIFEST.sha256) || { say "STOP: the staged files differ from MANIFEST.sha256"; exit 3; }
  if [ "${BUILD:-0}" = 1 ] && [ ! -e $T/venv.ok ]; then   # recipe of tt-project/t1841/job1841.sh
    UV=$(command -v uv || true); [ -n "$UV" ] || { say "STOP: no uv on this box"; exit 4; }
    export UV_CACHE_DIR=$T/uv-cache UV_PYTHON_INSTALL_DIR=$T/uv-python
    rm -rf $T/venv; PYV=3.10; [ -x /usr/bin/python3.10 ] && PYV=/usr/bin/python3.10
    HOME=$T/home nice -n 19 $UV venv --python $PYV $T/venv > $T/venv.log 2>&1 &&
      HOME=$T/home nice -n 19 $UV pip install --python $T/venv/bin/python --no-deps --index-strategy unsafe-best-match \
        --extra-index-url https://download.pytorch.org/whl/cpu -r $T/bin/requirements-ref.txt >> $T/venv.log 2>&1 ||
      { say "STOP: the Python environment did not build: $(tail -2 $T/venv.log | tr '\n' ' ' | cut -c1-300)"; exit 4; }
    touch $T/venv.ok; say "venv built: torch $($T/venv/bin/python -I -c 'import torch; print(torch.__version__)' 2>&1 | tail -n 1)"
  fi
  if [ "${BUILD:-0}" = 1 ] && [ -n "${PARTLINK:-}" ]; then for f in $PARTLINK/vae/*.safetensors; do ln -sfn $f $M/vae/; done; fi
  [ "$(cat $SRCC 2>/dev/null)" = dc67ea77de7795a570a41f98dc97e48f66a5828b ] || { say "STOP: $SRCC does not read dc67ea77"; exit 3; }
  [ -x $VENV/bin/python ] && [ -d $SRC/hyperflow_h3_flash ] || { say "STOP: venv $VENV or source $SRC is missing"; exit 4; }
  (cd $M && nice -n 19 sha256sum -c --quiet $T/bin/SHA256SUMS.h3-parts) > $T/hash-h3.log 2>&1 \
    || { say "STOP: the MiniMax-H3 parts in $M differ from the list (hash-h3.log)"; exit 5; }
  # hyperflow_h3_flash_int8.py (the INT8 loader, not used by this render) is in the list but in none of our copies
  grep -v hyperflow_h3_flash_int8.py $T/bin/SHA256SUMS.fl2va_bf16 > $T/SHA256SUMS.fl2va_bf16.used
  (cd $W && nice -n 19 sha256sum -c --quiet $T/SHA256SUMS.fl2va_bf16.used) > $T/hash-flash.log 2>&1 \
    || { say "STOP: fl2va_bf16 in $W differs from the list (hash-flash.log)"; exit 5; }
  say "weights: the copies hash to the lists ($(grep -c . $T/bin/SHA256SUMS.h3-parts) + $(grep -c . $T/SHA256SUMS.fl2va_bf16.used) files, read in place)"
  for c in $PARTS model_index.json; do ln -sfn $M/$c $T/model/$c; done
  cp $T/bin/modular_model_index.json $T/model/
  ln -sfn $W/fl2va_bf16 $T/weights
  echo "model=$M weights=$W/fl2va_bf16 venv=$VENV src=$SRC" > $T/setup.ok
fi
flock -u 9; exec 9>&-
[ $S = setup ] && { say "set-up: $(cat $T/setup.ok)"; exit 0; }
mkdir -p $OUT
[ -e $OUT/DONE ] && { say "already done"; exit 0; }
(cd $T && sha256sum -c --quiet SEED-$S.sha256) || { say "STOP: the text state of $S is not whole (SEED-$S.sha256)"; exit 3; }
(cd $T/noise-s$K && sha256sum -c --quiet ../noise-s$K.sha256) || { say "STOP: the noise files of seed $K are not whole"; exit 3; }
[ -e $OUT/text-state.pt ] || cp $T/seed/$S/text-state.* $OUT/
# our other renders (python processes named ref1*.py): with ONE=1 any of them blocks, else one pinned to a CPU of CPUS
others() {
  local p a
  for p in $(pgrep -u "$(id -u)" -f 'ref1[0-9]*\.py' || true); do
    case $(cat /proc/$p/comm 2>/dev/null) in python*) ;; *) continue ;; esac
    a=$(taskset -cp $p 2>/dev/null | sed 's/.*: //'); [ -n "$a" ] || continue
    if [ "${ONE:-0}" = 1 ] || python3 -I -c 'import sys
def s(x): return {i for p in x.split(",") for i in range(int(p.split("-")[0]), int(p.split("-")[-1]) + 1)}
sys.exit(0 if s(sys.argv[1]) & s(sys.argv[2]) else 1)' "$a" "$CPUS"; then echo "$p($a)"; fi
  done
}
n=0
while b=$(others | tr '\n' ' '); [ -n "$b" ]; do
  [ $n -ge $WAIT_MIN ] && { say "STOP: other renders of ours hold these CPUs (or the box takes one only): $b"; exit 7; }
  n=$((n + 1)); sleep 60
done
load=$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)
[ "${MAXLOAD:-0}" = 0 ] || [ "$load" -le "$MAXLOAD" ] || { say "STOP: the 1-minute load is $load, over $MAXLOAD: not starting"; exit 7; }
avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
[ "$avail" -ge 200 ] || { say "STOP: only ${avail} GB of memory available, the order asks for 200"; exit 6; }
echo $$ > $OUT/pid; hostname -s > $OUT/node
[ -e $T/stop ] && [ ! -s $T/stop ] && { say "an empty stop file is here (an owner's pause): not starting"; exit 75; }
rm -f $T/stop
echo "task 1895 (FastH3): CPU-only render ($S seed $K), CPUs $CPUS, $THREADS threads (loop $LOOP_THREADS, 0 = the same), nice 19, pid $$, since $(date -u +%FT%TZ). To pause it: touch $T/stop" > $T/CLAIM-$S-s$K.txt
say "render: float32, 6 forwards, 243 frames, CPUs $CPUS, $THREADS threads (loop $LOOP_THREADS, 0 = the same), nice 19, load $load, ${avail} GB available; saved forwards: $(ls $OUT/forward??.pt 2>/dev/null | wc -l)"
exec nice -n 19 taskset -c $CPUS env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
  HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
  $VENV/bin/python -I -B $T/bin/ref1517.py flash --steps 6 --out $OUT \
  --prompt-file $T/in/$S-prompt.txt --image $T/in/$S-first.png --last-image $T/in/$S-last.png \
  --seed $K --height 768 --width 1344 --num-frames 243 --lift-min-duration \
  --hyperflow-src $SRC --model $T/model --weights $T/weights \
  --threads $THREADS --loop-threads $LOOP_THREADS --noise-dir $T/noise-s$K --transformer-dtype float32 --block-progress 4 --block-state ${BLOCK_STATE:-1} --yield-cmd "cat $T/stop"
