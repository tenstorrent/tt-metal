#!/usr/bin/env bash
# t2080 read B: the 17-frame rows of one arm's raw frames and the step by phase of its latents (lat2075.py: step
# into latent frames 5k over the mean of the other phases, rail and reel); plus the difference crops.
# Use: readB2080.sh <name> <raw.yuv> <vae-latent.npy>
#      readB2080.sh --pair <nameA> <yuvA> <nameB> <yuvB>   prints how different the two clips' frames are
# Rows: /home/smarton/fasth3/data/t2080/out/rowsB.txt (a name already there is replaced).
# Crops: /home/smarton/fasth3/private/t2080-phase17b/<name>-{rail,reel}.png
# Do not start it under fasth3-cpu: it calls fasth3-cpu itself for each step.
set -u
. "$(dirname "$0")/rd2080.inc"
if [ "${1:-}" = --pair ]; then
    [ $# -eq 5 ] || { sed -n '2,8p' "$0" >&2; exit 2; }
    check_yuv "$3"
    check_yuv "$5"
    exec "$CPU" "$PY" "$S/pair2080.py" "$2" "$3" "$4" "$5"
fi
[ $# -eq 3 ] || { sed -n '2,8p' "$0" >&2; exit 2; }
name=$1 yuv=$2 lat=$3
check_name "$name"
check_yuv "$yuv"
[ -s "$lat" ] || die "no latents: $lat"
T=$Q/tmp/read/$name.$$
mkdir -p "$T" || die "no tmp dir $T"
trap 'rm -rf -- "$T"' EXIT

r=$(rows17 "$yuv") || die "phase17 failed on $yuv"
echo "$name raw $r" > "$T/rows"
l=$("$CPU" "$PY" "$S/lat2075.py" "$lat" | awk '
    / shape / { sub(/.* shape /, ""); sh = $0 }
    $1 == "rail:" || $1 == "reel:" { s = s (n++ ? "; " : "") $1 " " $NF }
    END { if (n != 2) exit 1; print s " (latents " sh ")" }') || die "lat2075 failed on $lat"
echo "$name latent $l" >> "$T/rows"
crops "$yuv" "$name"

put_rows "$Q/out/rowsB.txt" "$name" "$T/rows" || die "could not write rowsB.txt"
cat "$T/rows"
