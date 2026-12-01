#!/bin/bash
# strip1110.sh CLIP OUT.png [WIDTH]: stills at 0/25/50/75/100% of the clip side by side (frame numbers in the file
# OUT.frames). The clip is data: ffmpeg only reads it. Runs under fasth3-cpu.
set -euo pipefail
clip=$1 out=$2 w=${3:-672}
n=$(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 "$clip")
sel="" list=""
for p in 0 25 50 75 100; do
  i=$(( (n - 1) * p / 100 ))
  sel="${sel:+$sel+}eq(n\\,$i)" list="$list $i"
done
ffmpeg -v error -y -i "$clip" -vf "select='$sel',scale=$w:-2,tile=5x1:padding=4" -frames:v 1 -update 1 "$out"
echo "$n frames; stills at frames$list" > "${out%.png}.frames"
cat "${out%.png}.frames"
