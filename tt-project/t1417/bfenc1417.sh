#!/bin/bash
# Task 1417, on a Beanfield box: the one encode of a finished clip from its lossless frames with the device twins' export
# settings (libx264 veryfast crf 17 mbtree=0 yuv420p 24 fps, no filter, no sound), by the static ffmpeg of the venv's
# imageio-ffmpeg wheel, on the spare cpus 3-5. usage: bfenc1417.sh KEY [FRAMES_DIR OUT.mp4]
set -u
B=/home/smarton/fasth3-ref1417; key=${1:?KEY}; o=$B/ref/$key
fr=${2:-$o/frames}; out=${3:-$o/$key.mp4}
[ -n "${2:-}" ] || [ -e "$o/done.json" ] || { echo "no done.json for $key"; exit 3; }
[ -s "$out" ] && { echo "have $out"; exit 0; }
ff=$(env -i HOME=$B/home PATH=/usr/bin:/bin $B/comfy-venv/bin/python -I -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())') || exit 4
n=$(ls "$fr" | grep -c '\.png$')
taskset -c 3-5 nice -n 19 "$ff" -v error -y -threads 3 -framerate 24 -i "$fr/%04d.png" -an -c:v libx264 -preset veryfast -crf 17 \
  -x264-params mbtree=0 -pix_fmt yuv420p -r 24 "${out%.mp4}.tmp.mp4" < /dev/null && mv "${out%.mp4}.tmp.mp4" "$out" || exit 5
echo "encoded $n frames: sha256 $(sha256sum "$out" | cut -c1-16), $(stat -c %s "$out") bytes, $("$ff" -version | head -n 1 | cut -c1-70)"
