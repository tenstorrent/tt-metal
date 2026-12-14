#!/bin/bash
# flread1792.sh fl4|fl  (task 1792) the flicker read of the first + last clips on the two lossy encodes and beside
# Console, from files already fetched (the same tables flflick1792.sh writes; used when its lossless copy is slow).
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/t1792
D=/home/smarton/fasth3/data/flash-authors-ref; F=$D/bf16-flicker; O=$D/rows/bf16-flicker
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
CON=/home/smarton/fasth3/data/flash-still/console23/ttc-lx-ex4s-e-s42-crf23.mp4
C=${1:?fl4 or fl}; case $C in fl4) ST=4 ;; fl) ST=6 ;; *) exit 2 ;; esac
run() { $R/tt-project/harness/bin/fasth3-cpu $PY -I $X/flick3-1792.py "$@"; }
mkdir -p $O
for m in one-enc:"one encode (x264 ultrafast crf 20)" crf23:"x264 defaults crf 23"; do
  k=${m%%:*}
  run --clip "authors fp32=$F/fp32$C-$k.mp4" --clip "ours (device, dense)=$F/ours$C-$k.mp4" \
      --label "first + last, $ST steps, ${m#*:}" --out $O/$C-$k.json | tee $O/$C-$k.txt || exit 8
done
run --clip "authors fp32=$F/fp32$C-crf23.mp4" --clip "ours (device, dense)=$F/ours$C-crf23.mp4" \
    --clip "Console LightX2V (10 s clip)=$CON" \
    --label "first + last, $ST steps, x264 defaults crf 23, beside Console" --out $O/$C-console.json | tee $O/$C-console.txt || exit 9
echo "flread $C: tables read"
