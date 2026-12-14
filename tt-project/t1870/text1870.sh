#!/bin/bash
# task 1870: the text state (the official ref2va conditioner over the prompt, the voice label and the two pictures:
# "<Audio 1>: <Picture 1>: [picture] <Picture 2>: [picture] prompt") for the constructed CPU reference, made once on
# the project host (8 threads through fasth3-cpu) and copied to the render box with the rig. Needs prep1870.sh done.
# Task 1792's first+last text state (flash-authors-ref/text-fl-s42) cannot serve: it is a first+last (fl2va) state
# for 107 frames, with no voice label and no reference list. That one took 846 s with the same pictures and prompt.
# From tt-project/t1841/text1841b.sh.
set -eu
D=${D1870:-/home/smarton/fasth3/data/flash-fl-voice-cpu-ref}; V=$D/in
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
[ -s $V/SHA256SUMS ] || { echo "no inputs yet: run prep1870.sh"; exit 1; }
(cd $V && sha256sum -c --quiet SHA256SUMS)
[ -e $D/text-s42/TEXT-DONE ] && { echo "the text state is already there: $D/text-s42"; exit 0; }
cd $D
FASTH3_CPU_THREAD_CAP=8 exec /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu $PY -I /home/smarton/fasth3/tt-metal/tt-project/t1870/ref1870.py flash --text-only \
  --out $D/text-s42 --reference-image-short-edge 768 --prompt-file $V/prompt.txt --reference $V/voice.wav \
  --anchor-first $V/first.png --anchor-last $V/last.png \
  --weights /home/smarton/fasth3/data/flash/ref2va_bf16 --model /home/smarton/models/minimax-h3 \
  --hyperflow-src /home/smarton/fasth3/data/t1446/src-gh-flash/repo/src \
  --seed 42 --height 768 --width 1344 --num-frames 243 --lift-min-duration --threads 8
