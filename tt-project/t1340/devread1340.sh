#!/bin/bash
# FastH3 task #1340: the device's own lossless decode of the one-pass-6 clip, cut to the OWN clip's frames
# 0..118, read with wobble1320.py on both windows: the cross-check of the CPU OWN clip and the leaves' P(OWN).
set -u
R=/home/smarton/fasth3/tt-metal
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
CPU=$R/tt-project/harness/bin/fasth3-cpu
P=/home/smarton/fasth3/private/erosmax-wobble-pulse
O=/home/smarton/fasth3/data/t1340
SRC=/home/smarton/fasth3/data/t1320/out/v1t/v1t-ex4s-10-f6-eu-s44.yuv
[ -e "$O/device-own-119.yuv" ] || { head -c $((1344 * 768 * 3 / 2 * 119)) "$SRC" > "$O/device-own-119.yuv.tmp" && mv "$O/device-own-119.yuv.tmp" "$O/device-own-119.yuv"; } || exit 1
[ -e "$P/rows-device-own.json" ] || "$CPU" env WOBBLE_SCALE=y "$PY" -I -B "$R/tt-project/t1320/wobble1320.py" \
  read "$P/rows-device-own.json" "device-own=$O/device-own-119.yuv" "device-full=$SRC" || { echo "read failed"; exit 1; }
echo DEVREAD-DONE
