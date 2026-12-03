#!/bin/bash
# export.sh SIZE IN OUT.mp4: the served encode (x264 veryfast crf 17, yuv420p, 24 fps; task 1205's export.sh recipe) of
# lossless frames. IN is a raw yuv420p .yuv of SIZE, or a PNG pattern (RGB; converted to tv-range yuv420p, smpte170m).
set -e
if [[ "$2" == *.yuv ]]; then src=(-f rawvideo -pix_fmt yuv420p -s "$1" -r 24 -i "$2"); vf=()
else src=(-framerate 24 -i "$2"); vf=(-vf "scale=out_color_matrix=bt601:out_range=tv:flags=bicubic,format=yuv420p"); fi
ffmpeg -v error -y "${src[@]}" "${vf[@]}" -an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p \
  -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv -r 24 "$3"
