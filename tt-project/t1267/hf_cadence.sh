#!/bin/bash
# hf_cadence.sh: task 1213's cadence line for the HyperFlow 1344x768 CPU/twin pair that task 1194 left on disk
# (pair H1), lossless and the served export of both sides. Output: /home/smarton/fasth3/data/t1267/hf-cadence/cad.jsonl
set -e
L=/home/smarton/fasth3/private/lightx2v-cadence-cpu
D=/home/smarton/fasth3/data
W=$D/t1267/hf-cadence
P="/home/smarton/fasth3/tt-metal/python_env/bin/python3 -I -B $L/cadence.py"
: > $W/cad.jsonl
one() {  # one NAME SIZE CLIP : lossless line, then export and its line (1213's run_all.sh)
  $P "$1" "$2" "$3" >> $W/cad.jsonl
  bash $L/export.sh "$2" "$3" "$W/$1.mp4"
  $P "$1.x264" "$2" "$W/$1.mp4" >> $W/cad.jsonl
}
one H1.cpu  1344x768 $D/t1185/cpu-hf/frames/%04d.png
one H1.twin 1344x768 $D/t1194/out/hf/hf-ex4s-n39-f8-a-s44.yuv
echo DONE
