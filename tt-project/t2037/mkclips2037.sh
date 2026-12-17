#!/bin/bash
# Task 2037: mp4 (picture + sound), the raw wav and npy beside it, and one strip of stills (2, 6, 8 and 9.5 s) per clip.
#   bash mkclips2037.sh <form out dir> <base arm> <form label> <dest dir> [threads]
# CPU only. Reads <out>/<arm>/s<seed>/{frames.yuv,audio.wav,audio.npy}; frames are 1344x768 yuv420p at 24 fps.
set -u
O=$1; ARM=$2; FORM=$3; DEST=$4; TH=${5:-4}
mkdir -p "$DEST" || exit 3
for a in "$ARM" "${ARM}_cue"; do
  case $a in *_cue) k=cue ;; *) k=plain ;; esac
  for s in 42 43 44; do
    d=$O/$a/s$s; n=$FORM-s$s-$k
    [ -s "$d/frames.yuv" ] && [ -s "$d/audio.wav" ] || { echo "MK missing $d"; continue; }
    cp "$d/audio.wav" "$DEST/$n.wav"; cp "$d/audio.npy" "$DEST/$n.npy"
    ffmpeg -nostdin -hide_banner -loglevel error -y -threads "$TH" -f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24 \
      -i "$d/frames.yuv" -i "$d/audio.wav" -c:v libx264 -preset fast -crf 21 -pix_fmt yuv420p -c:a aac -b:a 192k \
      -movflags +faststart "$DEST/$n.mp4" || { echo "MK mp4 failed $n"; continue; }
    ffmpeg -nostdin -hide_banner -loglevel error -y -threads "$TH" -f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24 \
      -i "$d/frames.yuv" -vf "select='eq(n,48)+eq(n,144)+eq(n,192)+eq(n,228)',scale=672:384,tile=4x1" -vsync 0 \
      -frames:v 1 -q:v 3 "$DEST/$n-stills.jpg" || echo "MK stills failed $n"
    echo "MK ok $n $(stat -c %s "$DEST/$n.mp4")"
  done
done
echo MK done
