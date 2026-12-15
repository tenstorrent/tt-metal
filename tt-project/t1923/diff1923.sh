#!/bin/bash
# Task 1923: the difference video of each exported clip (frame minus the frame before, absolute per colour channel,
# times 8; the first frame repeats the second so the frame count matches the colour video), then the region rows.
# One encode for all: libx264 veryfast crf 17, serving's x264-params, 24 fps. Project host, CPU, under fasth3-cpu.
#   diff1923.sh <clips folder> <out folder>
set -u
D=$1; O=$2; mkdir -p "$O"
X='colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0'
L="lutrgb=r='clip(val*8,0,255)':g='clip(val*8,0,255)':b='clip(val*8,0,255)'"
n=0
for f in "$D"/*-s4?-u00.mp4 "$D"/*-s4?-u25.mp4 "$D"/a-s4?-u10.mp4; do
  b=$(basename "$f" .mp4)
  if [ ! -s "$O/$b-diff.mp4" ]; then
    ffmpeg -nostdin -loglevel error -y -threads 4 -i "$f" -vf "format=gbrp,tblend=all_mode=difference,$L,tpad=start=1:start_mode=clone,setpts=N/(24*TB),format=yuv420p" \
      -r 24 -c:v libx264 -preset veryfast -crf 17 -x264-params "$X" -an "$O/$b-diff.tmp.mp4" && mv "$O/$b-diff.tmp.mp4" "$O/$b-diff.mp4" || { echo "T1923 DIFF FAIL $b"; continue; }
  fi
  n=$((n+1))
  [ $((n % 13)) -eq 0 ] && ttp progress report result --key "t1923-diff-$n" "difference videos: $n of 39 written" >/dev/null 2>&1
done
echo "T1923 DIFF done $n"
python_env/bin/python tt-project/t1923/region1923.py "$D"
