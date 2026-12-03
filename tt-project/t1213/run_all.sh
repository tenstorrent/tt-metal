#!/bin/bash
# run_all.sh: every pair of RULE.txt, lossless and the same export of both sides. Output: work/cad.jsonl
set -e
cd /home/smarton/fasth3/private/lightx2v-cadence-cpu
D=/home/smarton/fasth3/data
P="/home/smarton/fasth3/tt-metal/python_env/bin/python3 -I -B cadence.py"
: > work/cad.jsonl
one() {  # one NAME SIZE CLIP : lossless line, then export and its line
  $P "$1" "$2" "$3" >> work/cad.jsonl
  bash export.sh "$2" "$3" "work/$1.mp4"
  $P "$1.x264" "$2" "work/$1.mp4" >> work/cad.jsonl
}
one L1.cpu  1344x768 $D/t1185/cpu-lx/frames/%04d.png
one L1.twin 1344x768 $D/t1194/out/lx/lx-ex4s-n39-f4-a-s44.yuv
one L2.cpu  448x256 $D/t1124/ref-ex4-lx/frames/%04d.png
one L3.cpu  448x256 $D/t1124/ref-r3/frames/%04d.png
one H2.cpu  448x256 $D/t1124/ref-ex4-hf/frames/%04d.png
one H3.cpu  448x256 $D/t1124/ref-r1/frames/%04d.png
for v in s d e; do
  one L2.twin-$v 448x256 $D/t1124/out/lx.$v/lx.$v-ex4-s44.yuv
  one L3.twin-$v 448x256 $D/t1124/out/lx.$v/lx.$v-c4-s42.yuv
  one H2.twin-$v 448x256 $D/t1124/out/hf.$v/hf.$v-ex4-s44.yuv
  one H3.twin-$v 448x256 $D/t1124/out/hf.$v/hf.$v-c4-s42.yuv
done
echo DONE
