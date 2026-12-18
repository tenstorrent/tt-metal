#!/bin/bash
# Task 2082, low-files read (CPU only): decode a file, 17-frame rows, stillness rows, crops. Use: low2082.sh <tag> <file.mp4|.yuv> ...
set -u
ROOT=/home/smarton/fasth3/tt-metal; S=$ROOT/tt-project/t2082/scratch; S80=$ROOT/tt-project/t2080/scratch
PY=$ROOT/python_env/bin/python; CPU=$ROOT/tt-project/harness/bin/fasth3-cpu
T=/home/smarton/fasth3/data/t2082/tmp/low; C=/home/smarton/fasth3/private/t2082-low; mkdir -p "$T" "$C"
while [ $# -ge 2 ]; do
  tag=$1; f=$2; shift 2
  case "$f" in
    *.yuv) y=$f ;;
    *) y=$T/$tag.dec.yuv; "$CPU" ffmpeg -v error -y -i "$f" -an -f rawvideo -pix_fmt yuv420p "$y" || { echo "decode failed: $tag"; continue; } ;;
  esac
  { echo "== $tag"; "$CPU" "$PY" "$S80/phase17.py" --brief "$y"; "$CPU" "$PY" "$S/low2082.py" "$y" "$tag" "$C"; "$CPU" "$PY" "$S80/crops2075.py" "$y" "$tag" "$C" | tail -2; } 2>&1 | cut -c1-900
  case "$y" in "$T"/*) rm -f -- "$y" ;; esac
done
