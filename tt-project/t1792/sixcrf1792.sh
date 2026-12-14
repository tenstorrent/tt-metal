#!/bin/bash
# sixcrf1792.sh (task 1792, order o931): the 6-step text clips, authors fp32 against ours, both on x264 defaults
# crf 23, as a two-clip table (so "pick all" is blocks still in both, not in three clips as in six-console).
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/t1792
D=/home/smarton/fasth3/data/flash-authors-ref; F=$D/bf16-flicker; O=$D/rows/bf16-flicker
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
$R/tt-project/harness/bin/fasth3-cpu $PY -I $X/flick3-1792.py --clip "authors fp32=$F/fp32six-crf23.mp4" \
  --clip "ours (device, dense)=$F/ourssix-crf23.mp4" --label "text, 6 steps, x264 defaults crf 23" \
  --out $O/six-crf23.json | tee $O/six-crf23.txt || exit 8
echo "sixcrf: table read"
