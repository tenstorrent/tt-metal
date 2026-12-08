#!/bin/bash
# t1524 step 2, export stage: each arm's raw device frames (frames.yuv) through the tree's own export
# (tests/models/minimax_h3/common_av.py write_artifacts: rawvideo yuv420p -> libx264 preset medium crf 17 yuv420p),
# then fit1524.py on the mp4 (the same read as step 1). CPU only, one process at a time through fasth3-cpu.
# Resumable: an arm with its mp4 and rows is skipped. Kills nothing.
set -u
cd /home/smarton/fasth3/tt-metal || exit 1
D=/home/smarton/fasth3/data/t1524; O=$D/export; mkdir -p "$O"
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=tt-project/harness/bin/fasth3-cpu
PIC=/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4
for a in lxr-rfl hfr-rfl lx-fl lxr-fl lxr-rf hfr-fl lx-f; do
    [ -s "$D/$a/frames.yuv" ] || { echo "$a: no frames.yuv"; continue; }
    if [ ! -s "$O/$a.mp4" ]; then
        "$CPU" /usr/bin/ffmpeg -y -v error -f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24 -i "$D/$a/frames.yuv" \
            -c:v libx264 -preset medium -crf 17 -pix_fmt yuv420p -threads 4 "$O/$a.mp4.part.mp4" </dev/null || { echo "$a: ffmpeg failed"; continue; }
        mv "$O/$a.mp4.part.mp4" "$O/$a.mp4"
    fi
    case $a in *fl) last=$PIC/last.jpg;; *) last=-;; esac
    [ -s "$O/$a.rows.txt" ] || { "$CPU" "$PY" tt-project/t1524/fit1524.py "$PIC/first.jpg" "$last" "$O/$a.mp4" > "$O/$a.rows.part" 2>&1 </dev/null && mv "$O/$a.rows.part" "$O/$a.rows.txt"; }
    echo "$a: done"
done
echo "export done" > "$O/export.done"
