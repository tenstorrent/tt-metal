#!/bin/bash
# flick1792.sh put | enc NAME SRC [WxH] | fetch | read | console   (task 1792; the flicker read on one encode, message id 5688)
# The authors' runs keep their decoded frames lossless (frames/NNNN.png); their own clip is x264 High crf 23 and ours
# is x264 ultrafast crf 20, so a flicker ratio between those two files carries the encoder. Here their frames get our
# export's encode, and the three clips are read on it.
#   put          copy enc1792.py to /mnt/raid/smarton/fasth3-t1792/cmp/ on yyz2-c21u08 (ttp copy rsync, 3 KB)
#   enc NAME SRC [WxH]  on the box, nice 19 on CPUs 0-7,32-39 (the render has 8-31): SRC/frames, or the raw yuv420p
#                file SRC of size WxH (our device job's frames), -> flick/NAME-one-enc.mp4 (ultrafast crf 20, our
#                export's call), flick/NAME-lossless.mp4 (veryfast qp 0) and flick/NAME-crf23.mp4 (x264 defaults, crf 23:
#                the encode of the authors' own export and of TT Console's clips); seconds each
#   fetch        copy the box's flick/*.mp4 to $D/bf16-flicker/ (some tens of MB)
#   read         here, through fasth3-cpu: flick3-1792.py over the clips that are there; tables in $D/rows/bf16-flicker/
# Lock on the project host for put, enc, fetch: ttp lock --cpu yyz2-c21u08 -- bash tt-project/t1792/flick1792.sh ...
# Nothing here opens a device, and nothing touches the running render.
set -euo pipefail
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/t1792; D=/home/smarton/fasth3/data/flash-authors-ref
A=yyz2-c21u08; TB=/mnt/raid/smarton/fasth3-t1792
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=20"
RS=(rsync -a --partial -e "ssh -o BatchMode=yes -o ConnectTimeout=20")
TTP=$R/tt-project/harness/bin/ttp
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
F=$D/bf16-flicker; O=$D/rows/bf16-flicker
CONSOLE=/home/smarton/fasth3/data/flash-still/console-text/clips/ttc-lx-st1s-t-s42/ttc-lx-st1s-t-s42.mp4
OURS=$D/dev-text4-s42/run/t1792text-served-st1s-n107-f4-t-s42-d3.mp4
case "${1:-}" in
put)
  timeout 60 $SSH $A "mkdir -p $TB/cmp"
  $TTP copy -- "${RS[@]}" $X/enc1792.py $A:$TB/cmp/
  timeout 60 $SSH $A "sha256sum $TB/cmp/enc1792.py | cut -c1-16"; sha256sum $X/enc1792.py | cut -c1-16 ;;
enc)
  # enc NAME SRC [WxH]: SRC is a run folder with frames/ (the authors' PNG frames) or a raw yuv420p file with its size
  n=${2:?NAME}; src=${3:?SRC}; size=${4:-}
  if [ -n "$size" ]; then in="--yuv $src --size $size"; else in="--frames $src/frames"; fi
  timeout 280 $SSH $A "cd $TB && mkdir -p flick && for m in served:one-enc lossless:lossless crf23:crf23; do
    t0=\$(date +%s.%N)
    nice -n 19 taskset -c 0-7,32-39 venv/bin/python -I cmp/enc1792.py $in --out flick/$n-\${m#*:}.mp4 --mode \${m%%:*} || exit 1
    echo \"  \$(echo \"\$(date +%s.%N) - \$t0\" | bc) s\"
  done; ls -l flick/$n-*.mp4 | cut -c1-120" ;;
fetch)
  mkdir -p $F
  $TTP copy -- "${RS[@]}" --exclude='*.part.mp4' --include='*.mp4' --exclude='*' $A:$TB/flick/ $F/
  ls -l $F | cut -c1-140 ;;
read)
  mkdir -p $O
  run() { $R/tt-project/harness/bin/fasth3-cpu $PY -I $X/flick3-1792.py "$@"; }
  one=(--clip "authors fp32=$F/fp32-one-enc.mp4"); los=(--clip "authors fp32=$F/fp32-lossless.mp4")
  if [ -f $F/bf16-one-enc.mp4 ]; then one+=(--clip "authors bf16=$F/bf16-one-enc.mp4"); los+=(--clip "authors bf16=$F/bf16-lossless.mp4"); fi
  one+=(--clip "ours (device, dense)=$OURS")
  if [ -f $F/ours-lossless.mp4 ]; then los+=(--clip "ours (device, dense)=$F/ours-lossless.mp4"); one+=(--clip "ours re-encoded here=$F/ours-one-enc.mp4"); fi
  run "${one[@]}" --label "one encode (x264 ultrafast crf 20)" --out $O/one-encode.json | tee $O/one-encode.txt
  run "${los[@]}" --label "no codec loss (x264 qp 0)" --out $O/lossless.json | tee $O/lossless.txt
  run --clip "authors fp32 lossless=$F/fp32-lossless.mp4" --clip "authors fp32 our encode=$F/fp32-one-enc.mp4" \
      --clip "authors fp32 their crf 23=$D/ref-text4-s42/authors-export.mp4" \
      --label "the encoder's share on the authors' fp32 frames" --out $O/encoder-share.json | tee $O/encoder-share.txt ;;
console)
  # beside TT Console LightX2V's clip of the same prompt and seed (task 1762's, 243 frames, x264 High crf 23, no raw
  # frames on record): every clip on x264 defaults crf 23, each on its own stillest blocks (other content)
  mkdir -p $O
  c=(--clip "authors fp32=$F/fp32-crf23.mp4")
  [ -f $F/bf16-crf23.mp4 ] && c+=(--clip "authors bf16=$F/bf16-crf23.mp4")
  c+=(--clip "ours (device, dense)=$F/ours-crf23.mp4" --clip "Console LightX2V=$CONSOLE")
  $R/tt-project/harness/bin/fasth3-cpu $PY -I $X/flick3-1792.py "${c[@]}" --label "x264 defaults crf 23, beside Console" --out $O/console.json | tee $O/console.txt ;;
*) echo "usage: flick1792.sh put | enc NAME SRC [WxH] | fetch | read | console"; exit 2 ;;
esac
