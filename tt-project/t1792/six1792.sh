#!/bin/bash
# six1792.sh  (task 1792; run detached) the 6-step text clips on one encode: the authors' fp32 frames (ref-text-s42)
# and our device job's raw frames of the dense arm (-d5), each encoded three ways on yyz2-c21u08 (flick1792.sh enc),
# fetched, and read with flick3-1792.py: no codec loss, our export's encode, and x264 crf 23 beside Console LightX2V.
# Touches no render and no device.
set -euo pipefail
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/t1792; TTP=$R/tt-project/harness/bin/ttp; A=yyz2-c21u08
D=/home/smarton/fasth3/data/flash-authors-ref; F=$D/bf16-flicker; O=$D/rows/bf16-flicker
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
CONSOLE=/home/smarton/fasth3/data/flash-still/console-text/clips/ttc-lx-st1s-t-s42/ttc-lx-st1s-t-s42.mp4
OURS=$D/dev-text-s42/run/t1792text-served-st1s-n107-f6-t-s42-d5.mp4
$TTP lock --cpu $A -- bash $X/flick1792.sh enc fp32six ref-text-s42
$TTP lock --cpu $A -- bash $X/flick1792.sh enc ourssix dev-out/text/run/frames/t1792text-served-st1s-n107-f6-t-s42-d5.yuv 1344x768
$TTP lock --cpu $A -- bash $X/flick1792.sh fetch
run() { $R/tt-project/harness/bin/fasth3-cpu $PY -I $X/flick3-1792.py "$@"; }
run --clip "authors fp32=$F/fp32six-lossless.mp4" --clip "ours (device, dense)=$F/ourssix-lossless.mp4" \
    --label "6 steps, no codec loss (x264 qp 0)" --out $O/six-lossless.json | tee $O/six-lossless.txt
run --clip "authors fp32=$F/fp32six-one-enc.mp4" --clip "ours (device, dense)=$OURS" \
    --label "6 steps, one encode (x264 ultrafast crf 20)" --out $O/six-one-encode.json | tee $O/six-one-encode.txt
run --clip "authors fp32=$F/fp32six-crf23.mp4" --clip "ours (device, dense)=$F/ourssix-crf23.mp4" --clip "Console LightX2V=$CONSOLE" \
    --label "6 steps, x264 defaults crf 23, beside Console" --out $O/six-console.json | tee $O/six-console.txt
echo "six1792 $(TZ=America/Los_Angeles date +'%H:%M:%S PST'): tables read"
