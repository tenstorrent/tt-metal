#!/usr/bin/env bash
# t2080 read A: the 17-frame rows of one arm's raw frames, of the same frames after the tree's default export
# (x264 ultrafast crf 20) and after veryfast + zerolatency crf 17, each decoded back; plus the difference crops.
# Use: readA2080.sh <name> <raw.yuv>
# Rows: /home/smarton/fasth3/data/t2080/out/rowsA.txt (a name already there is replaced).
# Crops: /home/smarton/fasth3/private/t2080-phase17b/<name>-{rail,reel}.png and <name>-export-*-{rail,reel}.png
# Do not start it under fasth3-cpu: it calls fasth3-cpu itself for each step.
set -u
. "$(dirname "$0")/rd2080.inc"
[ $# -eq 2 ] || { sed -n '2,7p' "$0" >&2; exit 2; }
name=$1 yuv=$2
check_name "$name"
check_yuv "$yuv"
T=$Q/tmp/read/$name.$$
mkdir -p "$T" || die "no tmp dir $T"
trap 'rm -rf -- "$T"' EXIT

r=$(rows17 "$yuv") || die "phase17 failed on $yuv"
echo "$name raw $r" > "$T/rows"
crops "$yuv" "$name"

# dec <arm>: decode $T/<arm>.mp4 back, read it, crop it, drop it
dec() {
    "$CPU" ffmpeg -v error -y -i "$T/$1.mp4" -an -f rawvideo -pix_fmt yuv420p "$T/$1.dec.yuv" || die "decode failed: $1"
    r=$(rows17 "$T/$1.dec.yuv") || die "phase17 failed on the $1 decode"
    echo "$name $1 $r" >> "$T/rows"
    crops "$T/$1.dec.yuv" "$name-$1"
    rm -f -- "$T/$1.dec.yuv" "$T/$1.mp4"
}

PYTHONPATH=$TREE PYTHONDONTWRITEBYTECODE=1 "$CPU" "$PY" "$S/exp2080.py" "$yuv" "$T/export-default.mp4" > "$T/export.log" 2>&1 ||
    die "default export failed: $(tail -n 3 "$T/export.log" | cut -c1-300)"
dec export-default

"$CPU" ffmpeg -v error -y -f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24 -i "$yuv" -an -c:v libx264 -preset veryfast \
    -tune zerolatency -crf 17 -pix_fmt yuv420p -threads 4 "$T/export-vf-zl-crf17.mp4" || die "veryfast encode failed"
dec export-vf-zl-crf17

put_rows "$Q/out/rowsA.txt" "$name" "$T/rows" || die "could not write rowsA.txt"
cat "$T/rows"
