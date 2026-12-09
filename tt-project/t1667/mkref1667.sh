#!/usr/bin/env bash
# mkref1667.sh <own source clip with sound> [seconds, default 14.5]
# FastH3 task 1667, blx04 side: the pair's reference, /home/smarton/fasth3/data/t1667/in/ref.mp4. The source is
# looped to the asked length, scaled to cover 1920x1080 and cropped to it, 24 fps, libx264 veryfast crf 14, aac at
# 32 kHz (the audio VAE rate: another rate needs torchaudio for the resample, which the f201 venv lacks).
# One ffmpeg through the fasth3-cpu wrapper (niced, 2 threads). 348 frames of 1080p: about half a minute, under
# 2 minutes on a loaded host. The driver wants 13.7 s or more, the stage 14 s or more.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project
D=/home/smarton/fasth3/data/t1667; OUT=$D/in/ref.mp4; PART=$D/in/ref.part.mp4
die() { echo "MKREF1667 FAILED: $*"; exit 1; }
[ $# -ge 1 ] || die "usage: mkref1667.sh <source clip with sound> [seconds]"
SRC=$1; SEC=${2:-14.5}
[ -s "$SRC" ] || die "no file $SRC"
case $SEC in ''|*[!0-9.]*) die "seconds: a number" ;; esac
awk -v s="$SEC" 'BEGIN { exit !(s + 0 >= 14.0 && s + 0 <= 30) }' || die "seconds: 14 to 30"
AU=$(nice -n 19 ffprobe -v error -select_streams a -show_entries stream=codec_name -of csv=p=0 "$SRC" | head -n 1)
[ -n "$AU" ] || die "the source has no sound: $SRC"
SV=$(nice -n 19 ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate -of csv=p=0 "$SRC" | head -n 1)
[ -n "$SV" ] || die "the source has no video: $SRC"
echo "source: video $SV, sound $AU, $(nice -n 19 ffprobe -v error -show_entries format=duration -of csv=p=0 "$SRC" | head -n 1) s"
mkdir -p $D/in || die mkdir
FASTH3_CPU_THREADS=2 $P/harness/bin/fasth3-cpu ffmpeg -nostdin -hide_banner -loglevel warning -y \
  -stream_loop -1 -i "$SRC" -t "$SEC" -map 0:v:0 -map 0:a:0 \
  -vf "scale=1920:1080:force_original_aspect_ratio=increase:flags=lanczos,crop=1920:1080,fps=24,setsar=1,format=yuv420p" \
  -c:v libx264 -preset veryfast -crf 14 -threads 2 -c:a aac -b:a 192k -ar 32000 -ac 2 -movflags +faststart \
  "$PART" || die "ffmpeg"
V=$(nice -n 19 ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate -of csv=p=0 $PART | head -n 1)
A2=$(nice -n 19 ffprobe -v error -select_streams a -show_entries stream=codec_name -of csv=p=0 $PART | head -n 1)
DUR=$(nice -n 19 ffprobe -v error -show_entries format=duration -of csv=p=0 $PART | head -n 1)
[ "$V" = 1920,1080,24/1 ] || die "the result's video is '$V', not 1920,1080,24/1"
[ -n "$A2" ] || die "the result has no sound"
awk -v d="${DUR:-0}" 'BEGIN { exit !(d + 0 >= 14.0) }' || die "the result is ${DUR:-?} s long, under 14 s"
mv $PART $OUT || die "rename"
echo "MKREF1667 OK $OUT: $V, sound $A2, $DUR s, $(stat -c %s $OUT) bytes; now fit prompt.txt to it ($D/in/prompt.txt wins)"
