#!/bin/bash
# task 1469: the CPU reference render of task 1438 once more with only the video shift changed to 12 (the authors'
# script default; task 1438 ran 6): the authors' MiniMax-H3 code with the LightX2V adapter (4 forwards, first+last
# pictures, seed 44, 175 frames, 1344x768, float32) on a Beanfield box (host CPU only, no device). Everything stays
# under /mnt/raid/smarton/fasth3-t1469. First run on a box: the venv, then the public model files from Hugging Face
# without a token, each file checked against blx04's sha256 lists before anything reads it. Then the render at nice 19
# and idle I/O, pinned off the weka cores. Resumable: ref1438.py keeps forwardNN.pt after each forward and replays
# them; it leaves at the next saved forward once $T/LEAVE exists (exit 75).
# Exit 3 manifest, 4 venv, 5 download, 6 sha256 or memory, 75 left for another user, else the runner's own code.
set -uo pipefail
T=/mnt/raid/smarton/fasth3-t1469; OUT=$T/ref-s44; CPUS=${CPUS:-4-31}; THREADS=${THREADS:-28}; SHIFT=12
LORA=minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
export PATH=/usr/local/bin:/usr/bin:/bin
PARTS="audio_scheduler audio_vae processor scheduler tokenizer transformer vae"
say() { echo "[1469 $(date -u +%FT%TZ)] $*"; }
mkdir -p $T/home $T/run $T/model $OUT; cd $T/run
say "$(hostname) nproc $(nproc) cpus $CPUS threads $THREADS video shift $SHIFT; $(free -g | sed -n 2p)"
[ "$THREADS" -le 28 ] || { say "STOP: $THREADS threads asked, the limit is 28"; exit 6; }
if [ ! -e $T/setup.ok ]; then
  (cd $T && sha256sum -c --quiet MANIFEST.sha256) || { say "STOP: the staged files do not match MANIFEST.sha256"; exit 3; }
  if [ ! -e $T/venv.ok ]; then
    export UV_CACHE_DIR=$T/uv-cache
    rm -rf $T/venv
    nice -n 19 uv venv --python /usr/bin/python3.10 $T/venv && nice -n 19 uv pip install --python $T/venv/bin/python \
      --no-deps --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu \
      -r $T/bin/requirements-ref.txt || { say "STOP: the venv build failed"; exit 4; }
    touch $T/venv.ok; say "venv built: $($T/venv/bin/python -I -c 'import torch; print(torch.__version__)')"
  fi
  H="env -i PATH=/usr/bin:/bin HOME=$T/home HF_HOME=$T/hf-home HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 LANG=C.UTF-8"
  inc=(); for c in $PARTS; do inc+=(--include "$c/*"); done
  for try in 1 2 3; do
    nice -n 19 $H $T/venv/bin/hf download MiniMaxAI/MiniMax-H3 "${inc[@]}" --include model_index.json --local-dir $T/dl-minimax-h3 > $T/dl-h3.log 2>&1 \
      && nice -n 19 $H $T/venv/bin/hf download lightx2v/Minimax-h3-Turbo $LORA --local-dir $T/dl-lightx2v > $T/dl-lora.log 2>&1 && break
    say "download try $try failed: $(tail -n 2 $T/dl-h3.log $T/dl-lora.log 2> /dev/null | cut -c1-300 | tr '\n' ' ')"
    [ $try = 3 ] && { say "STOP: the model files did not download"; exit 5; }
    sleep 30
  done
  say "downloaded: $(du -sh $T/dl-minimax-h3 $T/dl-lightx2v | tr '\n' ' ')"
  (cd $T/dl-minimax-h3 && nice -n 19 sha256sum -c --quiet $T/bin/SHA256SUMS.h3-parts) \
    && (cd $T/dl-lightx2v && nice -n 19 sha256sum -c --quiet $T/bin/SHA256SUMS.lightx2v) \
    || { say "STOP: a downloaded file differs from blx04's sha256 list"; exit 6; }
  n=$(cd $T/dl-minimax-h3 && find $PARTS model_index.json -type f | wc -l)
  [ "$n" = "$(wc -l < $T/bin/SHA256SUMS.h3-parts)" ] || { say "STOP: $n model files on disk, the list has $(wc -l < $T/bin/SHA256SUMS.h3-parts)"; exit 6; }
  [ -z "$(find $T/dl-minimax-h3 $T/dl-lightx2v -type f ! -path '*/.cache/*' \( -name '*.bin' -o -name '*.pt' -o -name '*.pth' -o -name '*.ckpt' -o -name '*.pkl' \) | head -n 1)" ] \
    || { say "STOP: a downloaded weight file is not safetensors"; exit 6; }
  for c in $PARTS model_index.json; do ln -sfn $T/dl-minimax-h3/$c $T/model/$c; done
  cp $T/bin/modular_model_index.json $T/model/
  touch $T/setup.ok; say "setup ok: $n model files and the adapter equal blx04's sha256"
fi
[ -e $OUT/DONE ] && { say "$OUT/DONE exists: nothing to do"; exit 0; }
[ -e $T/LEAVE ] && { say "$T/LEAVE exists ($(head -c 200 $T/LEAVE)): not started"; exit 75; }
avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
[ "$avail" -ge 220 ] || { say "refused: $avail GB available; task 1438's render of the same length held about 150 GB"; exit 6; }
echo $$ > $OUT/pid; hostname -s > $OUT/node
# the box-side watch for other users (a tray soak, a serving-size process); it ends by itself with the render
setsid nohup bash $T/bin/watchdog1469.sh $$ > $OUT/watchdog.log 2>&1 < /dev/null &
say "render starts: $avail GB available"
exec nice -n 19 ionice -c 3 taskset -c $CPUS env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 \
  OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
  $T/venv/bin/python -I $T/bin/ref1438.py r3 --out $OUT --prompt-file $T/in/ex4-prompt.txt \
  --hyperflow-src $T/src-hyperflow/repo/src --model $T/model --weights $T/dl-lightx2v/$LORA \
  --image $T/in/ex4-first.png --last-image $T/in/ex4-last.png --seed 44 --height 768 --width 1344 --num-frames 175 \
  --threads $THREADS --noise-dir $T/noise-s44 --block-progress 4 --held-tool $T/bin/pulse1432.py \
  --lx-shift $SHIFT --yield-cmd "cat $T/LEAVE 2> /dev/null"
