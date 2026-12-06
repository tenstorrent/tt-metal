#!/bin/bash
# Task 1383, run 4985: the two steps run-b.sh did not reach (its decode stopped on the box check: BOX and HEAD reached
# past the leaves tiles' valid box x 0..352, y 256..512; both are now inside it). ONE decode (the leaves tiles of the
# picked arm, about 36 min), then its read. CPU only, through harness/bin/fasth3-cpu.
set -euo pipefail
R=/home/smarton/fasth3/tt-metal
PY="/home/smarton/fasth3/data/t1124/venv-ref/bin/python -I -B $R/tt-project/t1383/leaves1383.py"
exec "$R/tt-project/harness/bin/fasth3-cpu" bash -c "
  set -euo pipefail
  $PY decode
  $PY leaves
  echo stage c done"
