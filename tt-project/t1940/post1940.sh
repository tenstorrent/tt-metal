#!/bin/bash
# Task 1940, on blx04: a decode pulled from the CPU box (frames.npy, yuv420 as the device returns it) through the same
# export as the device clip (task 1936's export1936.py: hqdn3d, x264 crf 17, -u00 plain and -k25 sharpened as served),
# then the window measure beside the device's own seed 42 clip. One process at a time, through fasth3-cpu.
#   post1940.sh <decode folder name> <clip name> <SHIM_WIN>
set -u
ROOT=/home/smarton/fasth3/tt-metal; L=${L1940:-/home/smarton/fasth3/data/t1940/c31}; d=$1; clip=$2; win=$3
DEV=/home/smarton/fasth3/data/t1940/c21/out/s42a
cd "$ROOT" || exit 4
O=$L/exp/$d; mkdir -p "$O"
if [ ! -s "$O/$clip-k25.mp4" ]; then
  tt-project/harness/bin/fasth3-cpu python_env/bin/python tt-project/t1936/export1936.py "$O" "$clip=$L/out-dec/$d/frames.npy" > "$O/export.log" 2>&1 \
    || { echo "POST $d: export failed: $(tail -n 2 "$O/export.log" | tr '\n' ' ' | cut -c1-240)"; exit 4; }
fi
SPY=/home/smarton/sulphur/ltx-server/.venv/bin/python
tt-project/harness/bin/fasth3-cpu env PATH="$PATH" SHIM_WIN="$win" SHIM_REF="$DEV/base-s42-k25.mp4" "$SPY" -I -B tt-project/t1940/shim1940.py \
  "$O/$clip-k25.mp4" > "$O/shim-k25.txt" 2> "$O/shim.err" || { echo "POST $d: measure failed: $(tail -n 2 "$O/shim.err" | tr '\n' ' ' | cut -c1-240)"; exit 4; }
tt-project/harness/bin/fasth3-cpu env PATH="$PATH" SHIM_WIN="$win" SHIM_REF="$DEV/base-s42-u00.mp4" "$SPY" -I -B tt-project/t1940/shim1940.py \
  "$O/$clip-u00.mp4" > "$O/shim-u00.txt" 2>> "$O/shim.err" || { echo "POST $d: measure of u00 failed"; exit 4; }
echo "POST $d window $win: $(tail -n 1 "$O/shim-k25.txt" | tr -s ' ') ;; $(tail -n 1 "$O/shim-u00.txt" | tr -s ' ')"
