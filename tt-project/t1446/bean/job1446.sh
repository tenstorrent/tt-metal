#!/bin/bash
# task 1446: the CPU reference render of the authors' HyperFlow Flash code (github.com/Video-Rebirth/hyperflow-h3-flash)
# for one seed on a Beanfield box (host CPU only, no device). Everything stays under the folder this script's bin/ sits in.
# First run on a box: the venv, then the public model files from Hugging Face without a token (the route from blx04
# carries 0.5 MB/s, the 27 GB would take 15 h), each file checked against blx04's sha256 lists before anything reads it.
# Then the render, pinned off the weka cores (CPUs 1-2 and their siblings). Resumable: ref1446.py keeps forwardNN.pt
# after each forward and replays them.   job1446.sh SEED | job1446.sh 44-124f-track | 44-124f-trackhalf
# (a tag: task 1445's tracking shot from text at 124 frames, full or half size; coordinator updates of 13:00 and 13:25 PST 12-07)
# Exit 3 manifest, 4 venv, 5 download, 6 sha256 or memory, 7 a serving worker runs on the box, else the runner's code.
set -uo pipefail
T=$(cd "$(dirname "$0")/.." && pwd); TAG=${1:?seed or tag}; SEED=${TAG%%-*}; OUT=$T/ref-s$TAG; CPUS=${CPUS:-4-31}; THREADS=${THREADS:-28}
export PATH=/usr/local/bin:/usr/bin:/bin
PARTS="audio_scheduler audio_vae processor scheduler tokenizer vae"
say() { echo "[1446 $(date -u +%FT%TZ)] $*"; }
mkdir -p $T/home $T/run $T/model $OUT; cd $T/run
say "$(hostname) nproc $(nproc) tag $TAG cpus $CPUS threads $THREADS; $(free -g | sed -n 2p)"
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
      && $H $T/venv/bin/hf download VideoRebirthAI/hyperflow-h3-flash --include "fl2va_bf16/*" --local-dir $T/dl-flash > $T/dl-flash.log 2>&1 && break
    say "download try $try failed: $(tail -n 2 $T/dl-h3.log $T/dl-flash.log 2> /dev/null | cut -c1-300 | tr '\n' ' ')"
    [ $try = 3 ] && { say "STOP: the model files did not download"; exit 5; }
    sleep 30
  done
  say "downloaded: $(du -sh $T/dl-minimax-h3 $T/dl-flash | tr '\n' ' ')"
  (cd $T/dl-minimax-h3 && sha256sum -c --quiet $T/bin/SHA256SUMS.h3-parts) && (cd $T/dl-flash && sha256sum -c --quiet $T/bin/SHA256SUMS.fl2va_bf16) \
    || { say "STOP: a downloaded file differs from blx04's sha256 list"; exit 6; }
  n=$(cd $T/dl-minimax-h3 && find $PARTS model_index.json -type f | wc -l); nf=$(find $T/dl-flash/fl2va_bf16 -type f | wc -l)
  [ "$n" = "$(wc -l < $T/bin/SHA256SUMS.h3-parts)" ] || { say "STOP: $n model files on disk, the list has $(wc -l < $T/bin/SHA256SUMS.h3-parts)"; exit 6; }
  [ "$nf" = "$(wc -l < $T/bin/SHA256SUMS.fl2va_bf16)" ] || { say "STOP: $nf Flash files on disk, the list has $(wc -l < $T/bin/SHA256SUMS.fl2va_bf16)"; exit 6; }
  for c in $PARTS model_index.json; do ln -sfn $T/dl-minimax-h3/$c $T/model/$c; done
  cp $T/bin/modular_model_index.json $T/model/
  touch $T/setup.ok; say "setup ok: $n model files and $nf Flash files equal blx04's sha256"
fi
[ -e $OUT/DONE ] && { say "$OUT/DONE exists: nothing to do"; exit 0; }
# a reserve serving box: never start beside a warmed serving worker (read-only look at /proc, as guard1446.sh)
case $(hostname) in *c28u02* | *c28u08*)
  w=$(for d in $(awk '/^VmRSS:/ && $2 > 6000000 {print FILENAME}' /proc/[0-9]*/status 2> /dev/null); do
        c=$(tr '\0' ' ' < ${d%/status}/cmdline 2> /dev/null | cut -c1-120); case "$c" in "" | *fasth3-ref1446* | *weka*) ;; *) echo "${d%/status} $c" ;; esac; done | head -3)
  [ -z "$w" ] || { say "refused: a process that is not ours holds over 6 GB on this reserve serving box: $(echo "$w" | tr '\n' '|')"; exit 7; } ;;
esac
avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
[ "$avail" -ge 170 ] || { say "refused: $avail GB available; the render is given 170 GB beside the page cache"; exit 6; }
echo $$ > $OUT/pid; hostname -s > $OUT/node
rm -f $T/stop
setsid nohup bash $T/bin/guard1446.sh $TAG $$ > $T/guard-s$TAG.log 2>&1 < /dev/null &
say "render starts: $avail GB available"
case "$TAG" in
  *-124f-track) REQ=(--prompt-file $T/in/mo-prompt.txt --seed $SEED --height 768 --width 1344 --num-frames 124) ;;
  *-124f-trackhalf) REQ=(--prompt-file $T/in/mo-prompt.txt --seed $SEED --height 384 --width 672 --num-frames 124) ;;
  *-*) say "STOP: unknown tag $TAG"; exit 2 ;;
  *) REQ=(--prompt-file $T/in/ex4-prompt.txt --image $T/in/ex4-first.png --seed $SEED --height 768 --width 1344 --num-frames 107 --lift-min-duration) ;;
esac
exec taskset -c $CPUS env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
  $T/venv/bin/python -I $T/bin/ref1446.py flash --out $OUT "${REQ[@]}" \
  --hyperflow-src $T/src-flash/repo/src --model $T/model --weights $T/dl-flash/fl2va_bf16 \
  --threads $THREADS --noise-dir $T/noise-s$TAG --block-progress 4 --yield-cmd "cat $T/stop"
