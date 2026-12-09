#!/bin/bash
# job1659.sh: on a Beanfield CPU host, the CPU clip of the authors' ref2va code with HyperFlow 8 step v1.0 and our anchored
# first + last pictures of ex4, seed 44, 243 frames (task 1659): the text stage once, then the 8 forwards and the decode.
# Host CPUs only: no device is opened, nothing is reset. Everything lives under this folder (T). The render runs at
# nice 19 on CPUS (default 40-63, 24 threads: the highest-numbered CPUs of yyz2-c21u08's 64).
# It resumes: a forward saved as forwardNN.pt is read back and a block checkpoint goes on inside a forward.
# Exit: 0 done; 75 the rig left after a saved state because the stop file exists; 3-6 a set-up refusal.
set -uo pipefail
T=$(cd "$(dirname "$0")/.." && pwd); OUT=$T/ref-hfr-fl-s44; CPUS=${CPUS:-40-63}; THREADS=${THREADS:-24}
L=${LANE:-/mnt/raid/smarton/fasth3-c21u08}   # FastH3's lane folder on this box (task 1593): its weights are read, never written
export PATH=/usr/local/bin:/usr/bin:/bin
PARTS="audio_scheduler audio_vae processor scheduler tokenizer vae text_encoder transformer_ref"
LX=minimax_h3_hyperflow_8step_v1.0.safetensors; NEED_GB=${NEED_GB:-240}
say() { echo "[1659 $(date -u +%FT%TZ)] $*"; }
case $T in /mnt/raid/smarton/fasth3-c21u08/cpu1659) ;; *) say "STOP: this is $T, not the task's folder"; exit 3 ;; esac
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
  n1=$(grep -c . $T/bin/SHA256SUMS.h3-parts)
  # the weights: the lane's copies when they hash to the lists (read-only links), else a tokenless fetch into T
  M=$L/models/minimax-h3; W=$L/models/lightx2v-h3-turbo
  if [ -d $M/transformer_ref ] && [ -d $M/text_encoder ] && (cd $M && nice -n 19 sha256sum -c --quiet $T/bin/SHA256SUMS.h3-parts) > $T/hash-h3.log 2>&1; then
    say "H3 parts: the lane's copy hashes to the list ($n1 files)"
  else
    M=$T/dl-minimax-h3; say "H3 parts: the lane's copy is absent or differs: fetching into $M"
  fi
  if [ -e $W/$LX ] && (cd $W && nice -n 19 sha256sum -c --quiet $T/bin/SHA256SUMS.lx) > $T/hash-lx.log 2>&1; then
    say "HyperFlow adapter: the lane's copy hashes to the list"
  else
    W=$T/dl-lx; say "HyperFlow adapter: the lane's copy is absent or differs: fetching into $W"
  fi
  if [ $M = $T/dl-minimax-h3 ] || [ $W = $T/dl-lx ]; then  # the fetch takes about 140 GB; 100 GB of the disk stays free
    [ "$(df -BG --output=avail $T | tail -n 1 | tr -dc 0-9)" -ge 250 ] || { say "STOP: under 250 GB free on the disk of $T: no fetch"; exit 6; }
  fi
  H="env -i PATH=/usr/bin:/bin HOME=$T/home HF_HOME=$T/hf-home HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 LANG=C.UTF-8"
  if [ $M = $T/dl-minimax-h3 ]; then
    inc=(); for c in $PARTS; do inc+=(--include "$c/*"); done
    ok=0; for try in 1 2 3 4 5; do
      nice -n 19 $H $T/venv/bin/hf download MiniMaxAI/MiniMax-H3 "${inc[@]}" --include model_index.json --local-dir $M && { ok=1; break; }
      sleep 30
    done
    [ $ok = 1 ] && (cd $M && nice -n 19 sha256sum -c --quiet $T/bin/SHA256SUMS.h3-parts) || { say "STOP: the H3 parts could not be fetched or differ from the list"; exit 5; }
  fi
  if [ $W = $T/dl-lx ]; then
    ok=0; for try in 1 2 3 4 5; do
      nice -n 19 $H $T/venv/bin/hf download VideoRebirthAI/hyperflow $LX --local-dir $W && { ok=1; break; }
      sleep 30
    done
    [ $ok = 1 ] && (cd $W && nice -n 19 sha256sum -c --quiet $T/bin/SHA256SUMS.lx) || { say "STOP: the HyperFlow adapter could not be fetched or differs from the list"; exit 5; }
  fi
  [ -e $M/model_index.json ] || { say "STOP: $M has no model_index.json"; exit 6; }
  [ -e $T/src-hyperflow/repo/src/hyperflow_h3/__init__.py ] || { say "STOP: the authors' HyperFlow code is not staged"; exit 6; }
  for c in $PARTS model_index.json; do ln -sfn $M/$c $T/model/$c; done
  cp $T/bin/modular_model_index.json $T/model/
  ln -sfn $W/$LX $T/weights.safetensors
  echo "model=$M weights=$W/$LX" > $T/setup.ok
  say "set-up done: $(cat $T/setup.ok)"
fi
[ -e $OUT/DONE ] && { say "already done"; exit 0; }
[ "$(nproc --all)" -ge 32 ] || { say "STOP: $(nproc --all) CPUs here, the plan needs CPUs $CPUS"; exit 6; }
avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
[ "$avail" -ge "$NEED_GB" ] || { say "STOP: ${avail} GB of memory available, under the $NEED_GB GB this render needs (peak about 190 GB)"; exit 6; }
echo $$ > $OUT/pid; hostname -s > $OUT/node
[ -e $T/stop ] && [ ! -s $T/stop ] && { say "an empty stop file is here (an owner's pause): not starting"; exit 75; }
rm -f $T/stop  # the guard's own stop file (it has a line of text)
setsid nohup bash $T/bin/guard1659.sh $$ > $T/guard.log 2>&1 < /dev/null &
RUN="nice -n 19 taskset -c $CPUS env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS GLIBC_TUNABLES=glibc.malloc.hugetlb=1 $T/venv/bin/python -I $T/bin/ref1659.py"
ARGS="--out $OUT --prompt-file $T/in/ex4-prompt.txt --model $T/model --weights $T/weights.safetensors --hyperflow-src $T/src-hyperflow/repo/src --seed 44 --height 768 --width 1344 --num-frames 243 --first $T/in/anchor-first.png --last $T/in/anchor-last.png --arm-json $T/in/arm.json --threads $THREADS --stop-file $T/stop"
if [ ! -e $OUT/text-state.pt ]; then
  say "text stage: CPUs $CPUS, $THREADS threads, nice 19, ${avail} GB available"
  $RUN --stage text $ARGS; rc=$?
  [ $rc = 0 ] && [ -e $OUT/text-state.pt ] || { say "STOP: the text stage ended with $rc and wrote no text-state.pt"; [ $rc = 0 ] && rc=7; exit $rc; }
  [ -e $T/stop ] && { say "the stop file is here after the text stage: leaving"; exit 75; }
fi
say "render: fp32 in memory, 8 forwards, 243 frames, CPUs $CPUS, $THREADS threads, nice 19, ${avail} GB available; saved forwards: $(ls $OUT/forward??.pt 2>/dev/null | wc -l)"
exec $RUN --stage run $ARGS
