#!/bin/bash
# task 1420: the CPU reference render of the authors' HyperFlow code for one seed on a Beanfield box (host CPU only, no
# device). Everything stays under /home/smarton/fasth3-ref1420. First run on a box: the venv, then the public model files
# from Hugging Face without a token (the route from blx04 carries 0.5 MB/s, the 75 GB would take two days), each file
# checked against blx04's sha256 lists before anything reads it. Then the render, pinned off the weka cores (CPUs 1-2 and
# their siblings). Resumable: ref1420.py keeps forwardNN.pt after each forward and replays them.   job1420.sh SEED
# Exit 3 manifest, 4 venv, 5 download, 6 sha256 or memory, else the runner's own code.
set -uo pipefail
T=/home/smarton/fasth3-ref1420; SEED=${1:?seed}; OUT=$T/ref-s$SEED; CPUS=${CPUS:-4-31}; THREADS=${THREADS:-28}
export PATH=/usr/local/bin:/usr/bin:/bin
PARTS="audio_scheduler audio_vae processor scheduler tokenizer transformer vae"
say() { echo "[1420 $(date -u +%FT%TZ)] $*"; }
mkdir -p $T/home $T/run $T/model $OUT; cd $T/run
say "$(hostname) nproc $(nproc) seed $SEED cpus $CPUS threads $THREADS; $(free -g | sed -n 2p)"
if [ ! -e $T/setup.ok ]; then
  (cd $T && sha256sum -c --quiet MANIFEST.sha256) || { say "STOP: the staged files do not match MANIFEST.sha256"; exit 3; }
  if [ ! -e $T/venv.ok ]; then
    export UV_CACHE_DIR=$T/uv-cache
    rm -rf $T/venv
    nice -n 10 uv venv --python /usr/bin/python3.10 $T/venv && nice -n 10 uv pip install --python $T/venv/bin/python \
      --no-deps --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu \
      -r $T/bin/requirements-ref.txt || { say "STOP: the venv build failed"; exit 4; }
    touch $T/venv.ok; say "venv built: $($T/venv/bin/python -I -c 'import torch; print(torch.__version__)')"
  fi
  H="env -i PATH=/usr/bin:/bin HOME=$T/home HF_HOME=$T/hf-home HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 LANG=C.UTF-8"
  inc=(); for c in $PARTS; do inc+=(--include "$c/*"); done
  for try in 1 2 3; do
    $H $T/venv/bin/hf download MiniMaxAI/MiniMax-H3 "${inc[@]}" --include model_index.json --local-dir $T/dl-minimax-h3 > $T/dl-h3.log 2>&1 \
      && $H $T/venv/bin/hf download VideoRebirthAI/hyperflow minimax_h3_hyperflow_8step_v1.0.safetensors --local-dir $T/dl-hyperflow > $T/dl-lora.log 2>&1 && break
    say "download try $try failed: $(tail -n 2 $T/dl-h3.log $T/dl-lora.log 2> /dev/null | cut -c1-300 | tr '\n' ' ')"
    [ $try = 3 ] && { say "STOP: the model files did not download"; exit 5; }
    sleep 30
  done
  say "downloaded: $(du -sh $T/dl-minimax-h3 $T/dl-hyperflow | tr '\n' ' ')"
  (cd $T/dl-minimax-h3 && sha256sum -c --quiet $T/bin/SHA256SUMS.h3-parts) && (cd $T/dl-hyperflow && sha256sum -c --quiet $T/bin/SHA256SUMS.lora) \
    || { say "STOP: a downloaded file differs from blx04's sha256 list"; exit 6; }
  n=$(cd $T/dl-minimax-h3 && find $PARTS model_index.json -type f | wc -l)
  [ "$n" = "$(wc -l < $T/bin/SHA256SUMS.h3-parts)" ] || { say "STOP: $n model files on disk, the list has $(wc -l < $T/bin/SHA256SUMS.h3-parts)"; exit 6; }
  for c in $PARTS model_index.json; do ln -sfn $T/dl-minimax-h3/$c $T/model/$c; done
  cp $T/bin/modular_model_index.json $T/model/
  touch $T/setup.ok; say "setup ok: $n model files and the adapter equal blx04's sha256"
fi
[ -e $OUT/DONE ] && { say "$OUT/DONE exists: nothing to do"; exit 0; }
avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
[ "$avail" -ge 170 ] || { say "refused: $avail GB available; the render holds about 141 GB beside the page cache"; exit 6; }
echo $$ > $OUT/pid; hostname -s > $OUT/node
say "render starts: $avail GB available"
exec taskset -c $CPUS env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
  $T/venv/bin/python -I $T/bin/ref1420.py r1 --out $OUT --prompt-file $T/in/ex4-prompt.txt \
  --hyperflow-src $T/src-hyperflow/repo/src --model $T/model --weights $T/dl-hyperflow/minimax_h3_hyperflow_8step_v1.0.safetensors \
  --image $T/in/ex4-first.png --seed $SEED --height 768 --width 1344 --num-frames 107 --lift-min-duration \
  --threads $THREADS --noise-dir $T/noise-s$SEED --block-progress 4
