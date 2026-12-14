#!/bin/bash
# task 1841: the text state (text encoder with the picture reference and the voice) for the authors' ref2va run,
# made once on the project host (8 threads through fasth3-cpu), copied to the render box with the rig
set -eu
D=/home/smarton/fasth3/data/flash-voice-authors; V=$D/in/voice
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
cd $D
FASTH3_CPU_THREAD_CAP=8 exec /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu $PY -I /home/smarton/fasth3/tt-metal/tt-project/t1841/ref1841.py flash --text-only \
  --out $D/text-voice-s42-e768 --reference-image-short-edge 768 --prompt-file $V/prompt.txt --reference $V/first.png --reference $V/voice.wav \
  --weights /home/smarton/fasth3/data/flash/ref2va_bf16 --model /home/smarton/models/minimax-h3 \
  --hyperflow-src /home/smarton/fasth3/data/t1446/src-gh-flash/repo/src \
  --seed 42 --height 768 --width 1344 --num-frames 243 --lift-min-duration --threads 8
