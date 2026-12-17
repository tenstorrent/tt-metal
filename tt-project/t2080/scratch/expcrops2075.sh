#!/bin/bash
# t2075: the look crops of the export arms (decoded mp4 -> crops2075.py). Use: expcrops2075.sh <exp dir> <crop dir> <arm> ...
set -u
E=$1; P=$2; shift 2
S=$(cd "$(dirname "$0")" && pwd)
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
for a in "$@"; do
    ffmpeg -v error -y -i "$E/v6-$a.mp4" -an -f rawvideo -pix_fmt yuv420p "$E/v6-$a.dec.yuv" || exit 1
    "$PY" "$S/crops2075.py" "$E/v6-$a.dec.yuv" "export-$a" "$P"
    rm -f -- "$E/v6-$a.dec.yuv"
done
