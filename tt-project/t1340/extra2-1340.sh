#!/usr/bin/env bash
# FastH3 task #1340: second extra test (EXTRA-2-LX-STILL.txt): the still round trip on LightX2V's picture of the
# sign text, and the wobble read of the two lossless device clips, all 243 frames. Resumable.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
O=/home/smarton/fasth3/data/t1340
P=/home/smarton/fasth3/private/erosmax-wobble-pulse
CPU=tt-project/harness/bin/fasth3-cpu
export HF_HUB_OFFLINE=1
LX=/home/smarton/fasth3/data/t1299/out/lxh/lxh-ex4s-n243-f4-a-s44.yuv
EROS=/home/smarton/fasth3/data/t1320/out/v1t/v1t-ex4s-10-f6-eu-s44.yuv
$CPU "$PY" -I -B tt-project/t1340/encstill1340.py text lx
test -e "$P/rows-enc-still-lx-text.json" || $CPU env WOBBLE_SCALE=y "$PY" -I -B tt-project/t1320/wobble1320.py read \
  "$P/rows-enc-still-lx-text.json" "enc-still-lx-text=$O/enc-still-lx-text.yuv" "clip-lx=$LX" "clip-eros=$EROS"
echo "EXTRA2-DONE"
