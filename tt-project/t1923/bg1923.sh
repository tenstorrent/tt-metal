#!/bin/bash
# Task 1923: the project's own model-free measures on my clips (tools copied from origin/ltx-rt into <tools>):
# first_frames against the start picture (clips with no sharpen), then background stability of each arm against
# arm d (3+2 LCM, no sharpen) of the same seed. Project host, CPU, under fasth3-cpu.
#   bg1923.sh <clips folder> <tools folder> <start picture>
set -u
D=$1; T=$2; PIC=$3; PY=python_env/bin/python
if [ ! -s "$D/first_frames.jsonl" ]; then
  $PY "$T/h3_clip_measures.py" first_frames --pic "$PIC" "$D"/a-s4?-u00.mp4 "$D"/a0-s4?-u00.mp4 "$D"/b-s4?-u00.mp4 "$D"/c-s4?-u00.mp4 "$D"/d-s4?-u00.mp4 "$D"/e-s4?-u00.mp4 > "$D/first_frames.tmp" && mv "$D/first_frames.tmp" "$D/first_frames.jsonl"
  ttp progress report result --key t1923-first-frames "first-frames rows of 18 clips" >/dev/null 2>&1
fi
for s in 42 43 44; do
  for a in a-s$s-u25 a-s$s-u00 b-s$s-u00 c-s$s-u00 e-s$s-u00; do
    grep -q "$a.mp4" "$D/bg.jsonl" 2>/dev/null && continue
    OMP_NUM_THREADS=4 $PY "$T/h3_bg_stability.py" --pair "$D/d-s$s-u00.mp4" "$D/$a.mp4" >> "$D/bg.jsonl" || echo "T1923 BG FAIL $a"
  done
  ttp progress report result --key "t1923-bg-$s" "background stability rows, seed $s" >/dev/null 2>&1
done
echo "T1923 BG done $(wc -l < "$D/bg.jsonl")"
