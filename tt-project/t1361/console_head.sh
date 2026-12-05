#!/bin/bash
# Task 1361: head row (measure1334.py rows) of the three TT Console LightX2V clips of the chat (read in place), so the
# Console row of the answer has its head-duck cell. CPU only; writes under data/t1361/console-head.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
D=/home/smarton/fasth3/data/t1361
B1=/home/smarton/chat-run/cb/b1
"$T/harness/bin/fasth3-cpu" "$PY" -I "$T/t1334/measure1334.py" rows "$D/console-head" "$D/frames/ex4-first.png" - \
    "$B1/ttc-s44.mp4" "$B1/ttc-s42.mp4" "$B1/ttc-s43.mp4" </dev/null
echo "console head done rc $?"
