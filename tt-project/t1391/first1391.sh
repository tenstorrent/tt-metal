#!/bin/bash
# Task 1391: first.py (read only, unchanged) on the six lossless clips of task 1380's job 127.
# first.py opens a clip with ffprobe, so each .yuv is wrapped as y4m (the same frames, no encode) in this task's own
# temp folder, checked back against the .yuv by sha256, read, and removed. One clip at a time. Run under fasth3-cpu.
#   first1391.sh OUT.txt
set -u
OUT=$1
S=/home/smarton/fasth3/data/t1380/out/srv
TMP=/home/smarton/fasth3/data/t1391/tmp
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
mkdir -p "$TMP"
: > "$OUT.part"
for seed in 42 43 44; do
  for arm in tree text; do
    n=srv-ex4-10-$arm-s$seed
    ffmpeg -v error -f rawvideo -pixel_format yuv420p -video_size 1344x768 -framerate 24 -i "$S/$n.yuv" \
      -f yuv4mpegpipe -y "$TMP/$n.y4m" || { echo "$n wrap failed" >> "$OUT.part"; continue; }
    a=$(sha256sum < "$S/$n.yuv" | cut -c1-64)
    b=$(ffmpeg -v error -i "$TMP/$n.y4m" -f rawvideo -pix_fmt yuv420p - | sha256sum | cut -c1-64)
    line=$("$PY" -I /home/smarton/chat-run/first.py "$TMP/$n.y4m")
    echo "$line | wrap $([ "$a" = "$b" ] && echo same-frames || echo DIFFERS) ${a:0:12}" >> "$OUT.part"
    rm -f "$TMP/$n.y4m"
  done
done
mv "$OUT.part" "$OUT"
echo first1391 done
