#!/bin/bash
# job1536.sh: on a Beanfield CPU host, the whole bf16 CPU clip of the authors' Flash code for seed 42 (task 1536).
# Host CPUs only: no device is opened, nothing is reset. Everything lives under this folder (T). The render runs at
# nice 19 on CPUS (default 16-31, 16 threads; device lane 3 of that box has 0,3,32,35,42-47 and 60-63).
# It resumes: a forward saved as forwardNN.pt is read back, so a restart after a stop goes on from the last one.
# Exit: 0 done; 75 the rig left between two forwards because the stop file exists; 3-6 a set-up refusal.
set -uo pipefail
T=$(cd "$(dirname "$0")/.." && pwd); OUT=$T/ref-bf16-s42; CPUS=${CPUS:-16-31}; THREADS=${THREADS:-16}
L=${LANE:-/mnt/raid/smarton/fasth3-dev1452}   # device lane 3's folder: its weights are read, never written
export PATH=/usr/local/bin:/usr/bin:/bin
PARTS="audio_scheduler audio_vae processor scheduler tokenizer vae"
say() { echo "[1536 $(date -u +%FT%TZ)] $*"; }
case $T in /mnt/raid/smarton/fasth3-t1536) ;; *) say "STOP: this is $T, not the task's folder"; exit 3 ;; esac
mkdir -p $T/home $T/run $T/model $OUT; cd $T/run
if [ ! -e $T/setup.ok ]; then
  (cd $T && nice -n 19 sha256sum -c --quiet MANIFEST.sha256) || { say "STOP: the staged files differ from the manifest"; exit 3; }
  if [ ! -e $T/venv.ok ]; then
    UV=$(command -v uv || true); for u in $HOME/.local/bin/uv $HOME/.cargo/bin/uv; do [ -z "$UV" ] && [ -x $u ] && UV=$u; done
    export UV_CACHE_DIR=$T/uv-cache UV_PYTHON_INSTALL_DIR=$T/uv-python; rm -rf $T/venv
    if [ -n "$UV" ]; then
      PYV=3.10; [ -x /usr/bin/python3.10 ] && PYV=/usr/bin/python3.10
      nice -n 19 $UV venv --python $PYV $T/venv && nice -n 19 $UV pip install --python $T/venv/bin/python \
        --no-deps --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu \
        -r $T/bin/requirements-ref.txt || { say "STOP: the venv build (uv) failed"; exit 4; }
    else
      nice -n 19 /usr/bin/python3.10 -m venv $T/venv && PIP_CACHE_DIR=$T/pip-cache nice -n 19 $T/venv/bin/pip install -q \
        --no-deps --extra-index-url https://download.pytorch.org/whl/cpu \
        -r $T/bin/requirements-ref.txt || { say "STOP: no uv here and the venv build with python3.10 -m venv failed"; exit 4; }
    fi
    touch $T/venv.ok
  fi
  n1=$(grep -c . $T/bin/SHA256SUMS.h3-parts); n2=$(grep -c . $T/bin/SHA256SUMS.fl2va_bf16)
  # the weights: the lane's copies when they hash to the lists (read-only links), else a tokenless fetch into T
  M=$L/models/minimax-h3; W=$L/flash
  if [ -d $M ] && (cd $M && nice -n 19 sha256sum -c --quiet $T/bin/SHA256SUMS.h3-parts) > $T/hash-h3.log 2>&1; then
    say "H3 parts: the lane's copy hashes to the list ($n1 files)"
  else
    M=$T/dl-minimax-h3; say "H3 parts: the lane's copy is absent or differs: fetching into $M"
  fi
  if [ -d $W/fl2va_bf16 ] && (cd $W && nice -n 19 sha256sum -c --quiet $T/bin/SHA256SUMS.fl2va_bf16) > $T/hash-flash.log 2>&1; then
    say "Flash weights: the lane's copy hashes to the list ($n2 files)"
  else
    W=$T/dl-flash; say "Flash weights: the lane's copy is absent or differs: fetching into $W"
  fi
  H="env -i PATH=/usr/bin:/bin HOME=$T/home HF_HOME=$T/hf-home HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 LANG=C.UTF-8"
  if [ $M = $T/dl-minimax-h3 ]; then
    inc=(); for c in $PARTS; do inc+=(--include "$c/*"); done
    ok=0; for try in 1 2 3; do
      nice -n 19 $H $T/venv/bin/hf download MiniMaxAI/MiniMax-H3 "${inc[@]}" --include model_index.json --local-dir $M && { ok=1; break; }
      sleep 20
    done
    [ $ok = 1 ] && (cd $M && nice -n 19 sha256sum -c --quiet $T/bin/SHA256SUMS.h3-parts) || { say "STOP: the H3 parts could not be fetched or differ from the list"; exit 5; }
  fi
  if [ $W = $T/dl-flash ]; then
    ok=0; for try in 1 2 3; do
      nice -n 19 $H $T/venv/bin/hf download VideoRebirthAI/hyperflow-h3-flash --include "fl2va_bf16/*" --local-dir $W && { ok=1; break; }
      sleep 20
    done
    [ $ok = 1 ] && (cd $W && nice -n 19 sha256sum -c --quiet $T/bin/SHA256SUMS.fl2va_bf16) || { say "STOP: the Flash weights could not be fetched or differ from the list"; exit 5; }
  fi
  [ -e $M/model_index.json ] || { say "STOP: $M has no model_index.json"; exit 6; }
  for c in $PARTS model_index.json; do ln -sfn $M/$c $T/model/$c; done
  cp $T/bin/modular_model_index.json $T/model/
  ln -sfn $W/fl2va_bf16 $T/weights
  echo "model=$M weights=$W/fl2va_bf16" > $T/setup.ok
  say "set-up done: $(cat $T/setup.ok)"
fi
[ -e $OUT/DONE ] && { say "already done"; exit 0; }
# the forward 0 of task 1517 and the float32 reference's text state: copied in once, the manifest's copies stay
[ -e $OUT/text-state.pt ] || cp $T/seed/text-state.pt $OUT/text-state.pt
[ -e $OUT/forward00.pt ] || cp $T/seed/forward00.pt $OUT/forward00.pt
[ "$(nproc --all)" -ge 32 ] || { say "STOP: $(nproc --all) CPUs here, the plan needs CPUs $CPUS"; exit 6; }
avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
[ "$avail" -ge 100 ] || { say "STOP: ${avail} GB of memory available, under the 100 GB this render is given"; exit 6; }
echo $$ > $OUT/pid; hostname -s > $OUT/node
[ -e $T/stop ] && [ ! -s $T/stop ] && { say "an empty stop file is here (an owner's pause): not starting"; exit 75; }
rm -f $T/stop  # the guard's own stop file (it has a line of text)
echo "task 1536 (FastH3): CPU-only render, CPUs $CPUS, $THREADS threads, nice 19, pid $$, since $(date -u +%FT%TZ)" > $T/CLAIM.txt
setsid nohup env CHIP_STOP=${CHIP_STOP:-1} bash $T/bin/guard1536.sh $$ > $T/guard.log 2>&1 < /dev/null &
say "render: bf16, 6 forwards, CPUs $CPUS, $THREADS threads, nice 19, ${avail} GB available; saved forwards: $(ls $OUT/forward??.pt 2>/dev/null | wc -l)"
exec nice -n 19 taskset -c $CPUS env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
  $T/venv/bin/python -I $T/bin/ref1517.py flash --out $OUT \
  --prompt-file $T/in/ex4-prompt.txt --image $T/in/ex4-first.png --seed 42 --height 768 --width 1344 --num-frames 107 --lift-min-duration \
  --hyperflow-src $T/src-flash/repo/src --model $T/model --weights $T/weights \
  --threads $THREADS --noise-dir $T/noise-s42 --transformer-dtype bfloat16 --block-progress 4 --yield-cmd "cat $T/stop"
