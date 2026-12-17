#!/bin/bash
# Task 2069: the pair folder of one arm against the control of the same broker job (CPU only; run through fasth3-cpu).
# pair2069.sh <out dir of the job> <arm> "<arm label>" [control out dir]
# Writes /home/smarton/fasth3/private/t2069/<arm>/: each arm's own MP4 with its own sound (copies), the pair
# (control left, arm right, labelled; sound track 1 = control, track 2 = arm), stills, first-pass PSNR/SSIM, SHA256SUMS.
set -euo pipefail
OUT=$1 ARM=$2 LABEL=$3 COUT=${4:-$1}
DST=/home/smarton/fasth3/private/t2069/$ARM
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
mkdir -p "$DST"
C=$COUT/control-s42.mp4 A=$OUT/$ARM-s42.mp4
cp -f "$C" "$DST/control-s42.mp4"
cp -f "$A" "$DST/$ARM-s42.mp4"
txt() { printf "drawtext=fontfile=%s:text='%s':fontcolor=white:fontsize=26:box=1:boxcolor=black@0.6:x=12:y=12" "$FONT" "$1"; }
ffmpeg -nostdin -hide_banner -loglevel error -y -i "$C" -i "$A" -filter_complex \
  "[0:v]$(txt 'control: dense, 6 forwards at 48x84')[l];[1:v]$(txt "$LABEL")[r];[l][r]hstack=inputs=2[v]" \
  -map "[v]" -map 0:a:0 -map 1:a:0 -c:v libx264 -crf 14 -preset fast -pix_fmt yuv420p -c:a copy \
  -metadata:s:a:0 title=control -metadata:s:a:1 title="$ARM" -movflags +faststart "$DST/pair-control-vs-$ARM-s42.mp4"
SEL="select='eq(n\,0)+eq(n\,8)+eq(n\,24)+eq(n\,121)+eq(n\,242)',scale=672:384,tile=5x1"
ffmpeg -nostdin -hide_banner -loglevel error -y -i "$C" -i "$A" -filter_complex \
  "[0:v]$SEL[a];[1:v]$SEL[b];[a][b]vstack=inputs=2[v]" -map "[v]" -frames:v 1 "$DST/stills-control-over-$ARM-s42.png"
for n in 0 8 24 121 242; do
  ffmpeg -nostdin -hide_banner -loglevel error -y -i "$C" -i "$A" -filter_complex \
    "[0:v]select='eq(n\,$n)'[a];[1:v]select='eq(n\,$n)'[b];[a][b]hstack=inputs=2[v]" -map "[v]" -frames:v 1 \
    "$DST/frame$(printf %03d "$n")-control-left-$ARM-right.png"
done
ffmpeg -nostdin -hide_banner -i "$A" -i "$C" -lavfi "[0:v][1:v]psnr" -f null - 2>&1 | grep -o 'PSNR.*' > "$DST/first-pass.txt" || true
ffmpeg -nostdin -hide_banner -i "$A" -i "$C" -lavfi "[0:v][1:v]ssim" -f null - 2>&1 | grep -o 'SSIM.*' >> "$DST/first-pass.txt" || true
(cd "$DST" && sha256sum *.mp4 *.png first-pass.txt > SHA256SUMS)
ls -la "$DST"; cat "$DST/first-pass.txt"
