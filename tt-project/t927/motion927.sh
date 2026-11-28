#!/bin/bash
# t927 (t774's motion774.sh): mean absolute luma difference between consecutive frames of each clip, at 672x384: a
# continuous motion measure beside VBench's per-clip dynamic-degree flag.
# Run: fasth3-cpu bash motion927.sh <out folder>. Clips are <case>_<arm>.mp4.
set -euo pipefail
for clip in "$1"/*_s[0-9]_*.mp4; do
    m=$(ffmpeg -nostdin -v error -threads 4 -i "$clip" -filter_threads 2 \
        -vf "scale=672:384,tblend=all_mode=difference,signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=-" \
        -f null - | awk -F= '/YAVG/ {s += $2; n++} END {printf "%.4f", n ? s / n : -1}')
    echo "MOTION $(basename "$clip" .mp4) $m"
done
