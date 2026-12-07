#!/bin/bash
# Frame 8 (and 24, 96, 120) of the 11-27 clips of task #790, for the choice of the subject window.
set -u
O=/home/smarton/fasth3/data/t1440/nov
for L in 243 158; do
  for s in 0 1 2 3 4; do
    c=/home/smarton/fasth3/data/t790/out/eros4_f$L/seed$s.mp4
    ffmpeg -v error -y -threads 4 -i "$c" -vf "select='eq(n\,8)'" -vsync 0 -frames:v 1 "$O/f$L-s$s-n8.png" || echo "FAIL $c"
  done
  ffmpeg -v error -y -threads 4 $(for s in 0 1 2 3 4; do printf -- '-i %s ' "$O/f$L-s$s-n8.png"; done) \
    -filter_complex "[0][1][2][3][4]hstack=5,scale=3360:-1" "$O/sheet-f$L-n8.png" || echo "FAIL sheet $L"
done
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,pix_fmt,color_range,r_frame_rate,nb_frames,bit_rate -of default=nw=1 /home/smarton/fasth3/data/t790/out/eros4_f243/seed0.mp4
ffprobe -v error -show_entries stream=codec_name,codec_type,bit_rate -of csv=p=0 /home/smarton/fasth3/data/t790/out/eros4_f243/seed0.mp4
ls -la "$O" | head -20
