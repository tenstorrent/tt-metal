#!/bin/bash
# export1203.sh OUT.mp4 IN.yuv...: the served encode (sulphur ltx_server/h3.py X264_ARGS: x264 veryfast crf 17, 24 fps, no
# filter, no sound) of lossless yuv420p 1344x768 clips, each encoded on its own, then joined in order without re-encode.
set -e; out=$1; shift; d=$(dirname "$out"); l=$d/$(basename "$out" .mp4).txt; : > "$l"
for y in "$@"; do m=$d/$(basename "$y" .yuv).mp4
  ffmpeg -v error -y -f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24 -i "$y" -an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p \
    -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv -r 24 "$m" < /dev/null
  echo "file '$m'" >> "$l"; done
ffmpeg -v error -y -f concat -safe 0 -i "$l" -c copy "$out" < /dev/null
