#!/bin/bash
# pairs1558.sh: the pan-step pairs of task 1558. Left the authors' Flash code (float32, host CPUs, task 1446's clip),
# right our device's clip of the same request; under each colour video its difference to the frame before (x4).
# Run through fasth3-cpu: one ffmpeg at a time, 4 threads. Idempotent: a video that exists is kept.
set -euo pipefail
R=/home/smarton/fasth3/data/t1446/post-yyz2-c28u02-s44-124f-track
A=$R/ref-s44-124f-track.mp4
OUT=/home/smarton/fasth3/private/flash/pan-step; mkdir -p "$OUT"
X264=(-c:v libx264 -preset medium -crf 14 -pix_fmt yuv420p -movflags +faststart)
half() { # $1 input label, $2 name, $3 text
  echo "[$1]scale=672:384:flags=lanczos,format=gbrp,split=3[$2c][$2a][$2b];[$2b]tpad=start=1:start_mode=clone[$2p];[$2a][$2p]blend=all_mode=difference:shortest=1,lutrgb=r=val*4:g=val*4:b=val*4[$2d];[$2c]drawtext=text='$3':x=8:y=8:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.6[$2l]"
}
pair() { # $1 device clip, $2 name, $3 device label
  local o="$OUT/$2.mp4"
  [ -s "$o" ] || { /usr/bin/ffmpeg -v error -y -threads 4 -filter_threads 4 -i "$A" -i "$1" -an -filter_complex \
"$(half 0:v a 'authors code, float32, host CPUs');$(half 1:v d "$3");[al][dl]hstack[top];[ad][dd]hstack[bot];[top][bot]vstack,drawtext=text='frame %{n}   (steps at 60, 84, 108)':x=(w-tw)/2:y=h/2-28:fontsize=18:fontcolor=yellow:box=1:boxcolor=black@0.6[s]" \
    -map "[s]" -r 24 "${X264[@]}" "$o.tmp.mp4" < /dev/null && mv "$o.tmp.mp4" "$o"; }
  local s="$OUT/$2-quarter-speed.mp4"
  [ -s "$s" ] || { /usr/bin/ffmpeg -v error -y -threads 4 -i "$o" -an -vf "setpts=4*PTS" -r 24 "${X264[@]}" "$s.tmp.mp4" < /dev/null && mv "$s.tmp.mp4" "$s"; }
  echo "pair: $o and $s"
}
pair /home/smarton/fasth3/data/t1526/out/flashon-b5/flashon-b5-mos-n124-f6-t-s44.mp4 mo-s44-124f-authors-cpu-left-device-right 'our device, bf16 (task 1526)'
pair "$R/dev-124f.mp4" mo-s44-124f-authors-cpu-left-device-twin-right 'our device, bf16, same start noise (task 1445)'
