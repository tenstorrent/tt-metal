#!/bin/bash
# head1552.sh: read job 1's clips (seed 42, one same-noise pair per as-is shape, rendered on the landing head's
# policy and pipeline code) against task 1520's clips of the same seed and shape. Per shape: whether each arm's
# bytes equal 1520's, the pair's rows and sheet, and, where bytes differ, the pair's difference video. Then the
# still-block rows of all five pairs. Output in $DST; HEAD.txt holds the byte comparison. CPU only.
set -uo pipefail
T=$(cd "$(dirname "$0")" && pwd)
NEW=/home/smarton/fasth3/data/t1552/out/v1t OLD=/home/smarton/fasth3/data/t1520/out/v1t
FR=/home/smarton/fasth3/data/t1552/frames DST=/home/smarton/fasth3/private/erosmax-colour/t1552/head
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python CPU=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
mkdir -p "$DST"; : > "$DST/HEAD.txt"
for shape in 4-768x768 8-768x768 10-768x768 15-768x768 15-1344x768; do
    size=${shape#*-}; W=${size%x*}; H=${size#*x}; name=ex4s-$shape-s42
    on=$NEW/v1t-ex4s-$shape-f8-2p-s42.yuv off=$NEW/v1t-ex4s-$shape-f8-2o-s42.yuv
    [ -s "$on" ] && [ -s "$off" ] || { echo "$name MISSING" | tee -a "$DST/HEAD.txt"; continue; }
    line="$name"
    for arm in 2o 2p; do
        if cmp -s "$NEW/v1t-ex4s-$shape-f8-$arm-s42.yuv" "$OLD/v1t-ex4s-$shape-f8-$arm-s42.yuv"; then
            line="$line $arm=equal"
        else line="$line $arm=differs"; fi
    done
    echo "$line" | tee -a "$DST/HEAD.txt"
    [ -s "$DST/$name.json" ] || "$CPU" "$PY" "$T/rows1552.py" rows "$name" "$W" "$H" "$FR/ex4-first-$size.png" "$on" "$off" "$DST/$name.json"
    [ -s "$DST/$name.png" ] || "$CPU" "$PY" "$T/rows1552.py" sheet "$name" "$W" "$H" "$FR/ex4-first-$size.png" "$on" "$off" "$DST/$name.png"
    case "$line" in *differs*) [ -s "$DST/$name.mp4" ] || "$CPU" bash "$T/video1552.sh" "$W" "$H" "$on" "$off" "$DST/$name.mp4" > "$DST/$name.video.log" 2>&1 ;; esac
done
"$CPU" "$PY" "$T/still1552.py" "$DST" "$NEW" "$FR" "$DST/STILL.txt"
touch "$T/head1552.done"
