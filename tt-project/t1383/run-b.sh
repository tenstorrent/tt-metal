#!/bin/bash
# Task 1383, after task 1377's run-latent.sh (it waits for this task's place in fasth3-cpu, so the two never run at
# once): the text window's extra rows, ONE more decode (the leaves tiles of the picked arm, about 40 min), its read.
set -euo pipefail
R=/home/smarton/fasth3/tt-metal
P=/home/smarton/fasth3/private/erosmax-pulse-filter
PY="/home/smarton/fasth3/data/t1124/venv-ref/bin/python -I -B $R/tt-project/t1383/leaves1383.py"
exec "$R/tt-project/harness/bin/fasth3-cpu" bash -c "
  set -euo pipefail
  test -s $P/TABLE-LATENT.txt || { echo 'no TABLE-LATENT.txt: the latent run left no table'; exit 3; }
  $PY text
  $PY decode
  $PY leaves
  echo stage b done"
