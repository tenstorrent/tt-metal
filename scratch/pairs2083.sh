#!/bin/bash
# pairs2083.sh: look sheets, x16 difference crops and labelled MP4 pairs (key off left, key on right) of the five kept clips.
set -u
ROOT=/home/smarton/fasth3/tt-metal
W=$ROOT/tt-project/worktrees/t2083
OUT=/home/smarton/fasth3/private/anchor-step
D=/home/smarton/fasth3/data
CPU=$ROOT/tt-project/harness/bin/fasth3-cpu
PY=$ROOT/python_env/bin/python
cd "$ROOT" || exit 1
mkdir -p "$OUT"
pair() { # <off> <on> <out.mp4> <crop filter or empty>
  local pre="${4:+$4,}"
  "$CPU" ffmpeg -nostdin -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24 -i "$1" \
    -f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24 -i "$2" -filter_complex \
    "[0]${pre}drawtext=text='key off':x=12:y=12:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.6[a];[1]${pre}drawtext=text='key on':x=12:y=12:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.6[b];[a][b]hstack" \
    -c:v libx264 -crf 10 -preset fast -pix_fmt yuv420p -threads 4 "$3" || echo "FAIL $3"
}
for row in "flash-j432 $D/t2080/out/b/frames/ctl-s42.yuv" "hf8-s42 $D/t2080/out/hf/frames/hf8-s42.yuv" \
  "hf8-s43 $D/t2080/out/hf/frames/hf8-s43.yuv" "hf8-s44 $D/t2080/out/hf/frames/hf8-s44.yuv" \
  "lx4-s42 $D/t2080/out/lx/frames/lx4-s42.yuv"; do
  set -- $row
  tag=$1 off=$2 on=$D/t2083/out/$1-on.yuv
  [ "$tag" = flash-j432 ] || "$CPU" "$PY" "$W/scratch/look2083.py" "$off" "$on" "$tag" "$OUT" || echo "FAIL look $tag"
  "$CPU" "$PY" "$ROOT/tt-project/t2080/scratch/crops2075.py" "$off" "$tag-off" "$OUT" || echo "FAIL crops off $tag"
  "$CPU" "$PY" "$ROOT/tt-project/t2080/scratch/crops2075.py" "$on" "$tag-on" "$OUT" || echo "FAIL crops on $tag"
  pair "$off" "$on" "$OUT/$tag-pair.mp4" ""
  pair "$off" "$on" "$OUT/$tag-rail-x4.mp4" "crop=224:128:1120:176,scale=iw*4:ih*4:flags=neighbor"
  pair "$off" "$on" "$OUT/$tag-reel-x4.mp4" "crop=192:128:560:384,scale=iw*4:ih*4:flags=neighbor"
  echo "DONE $tag"
done
echo ALL-DONE
