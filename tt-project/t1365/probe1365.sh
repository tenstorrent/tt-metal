#!/bin/bash
# Task 1365: stream metadata of the clips (frames are decoded only to list their picture types; no change figure is read): codec, size, rate, frames, bitrate, picture types.
# usage: probe1365.sh OUT.txt clip.mp4...
out=$1; shift
: > "$out.part"
for f in "$@"; do
  s=$(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,profile,width,height,pix_fmt,r_frame_rate,avg_frame_rate,nb_frames,bit_rate,duration,has_b_frames -of default=nw=1 "$f" | tr '\n' ' ')
  n=$(ffprobe -v error -select_streams v:0 -show_entries packet=flags -of csv=p=0 "$f" | wc -l)
  a=$(ffprobe -v error -select_streams a -show_entries stream=codec_name -of csv=p=0 "$f" | tr '\n' ',')
  types=$(ffprobe -v error -select_streams v:0 -show_entries frame=pict_type -of csv=p=0 "$f" | tr -d '\n,')
  enc=$(head -c 4000000 "$f" | strings -n 20 | grep -m1 -E 'x264 - core|x265|Lavc|libsvt|options:' | cut -c1-900)
  echo "FILE $f | $s| packets=$n audio=$a size=$(stat -c %s "$f")" >> "$out.part"
  echo "TYPES $f $types" >> "$out.part"
  echo "ENC $f $enc" >> "$out.part"
done
mv "$out.part" "$out"
echo PROBE-DONE
