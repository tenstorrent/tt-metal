#!/bin/bash
# t1049: which render is the chat agent's clip? Mean PSNR (luma) of clip pairs of the same case and seed.
# A pair from the same starting noise and the same attention reads high; another attention state or
# another weights file reads lower. CPU only, one ffmpeg thread; run under fasth3-cpu.
# Output: one tab line a pair in $OUT (pair, case-seed, psnr_y mean dB).
set -u
D=/home/smarton/fasth3/private/dense-parity-v1t/mystic-build
OUT=${1:-$D/psnr.tsv}
TMP=$(mktemp "$OUT.XXXXXX")
one() { # name a b cs
    local y
    y=$(ffmpeg -nostdin -threads 1 -i "$2" -threads 1 -i "$3" -lavfi "[0:v][1:v]psnr" -an -f null - 2>&1 |
        sed -n 's/.*PSNR y:\([0-9.a-z]*\).*/\1/p' | tail -1)
    printf '%s\t%s\t%s\n' "$1" "$4" "${y:-failed}" >> "$TMP"
}
for cs in "4 42" "1 42" "4 43" "1 43"; do
    set -- $cs
    c=$1 s=$2 k="c$1-s$2"
    T=$D/refs/turbo8e-slo-ex$c-t2v-10s_$s.mp4
    M=$D/refs/mystic8e-slo-ex$c-t2v-10s_$s.mp4
    TD=$D/t1048/turbo-euler-served-dense-$k.mp4
    TS=$D/t1048/turbo-euler-served-sol-$k.mp4
    one "turbo8e|t1048-turbo-dense" "$T" "$TD" "$k"
    one "turbo8e|t1048-turbo-sol" "$T" "$TS" "$k"
    one "t1048-turbo-dense|t1048-turbo-sol" "$TD" "$TS" "$k"
    one "mystic8e|s025" "$M" "$D/clips/s025-$k.mp4" "$k"
    one "s025|s020" "$D/clips/s025-$k.mp4" "$D/clips/s020-$k.mp4" "$k"
    one "s025|s015" "$D/clips/s025-$k.mp4" "$D/clips/s015-$k.mp4" "$k"
    one "s025|t1048-turbo-dense" "$D/clips/s025-$k.mp4" "$TD" "$k"
    one "mystic8e|turbo8e" "$M" "$T" "$k"
    one "mystic8e|t1048-turbo-sol" "$M" "$TS" "$k"
done
mv "$TMP" "$OUT"
echo "psnr done: $OUT"
