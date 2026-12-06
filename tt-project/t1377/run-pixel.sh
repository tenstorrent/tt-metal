#!/bin/bash
# Task 1377, pixel arms: filtered clips, rows and the table. CPU only, one fasth3-cpu process (4 threads, nice 19).
# Resumes: finished clips, exports and rows are skipped.
set -euo pipefail
R=/home/smarton/fasth3/tt-metal
P=/home/smarton/fasth3/private/erosmax-pulse-filter
PY="/home/smarton/fasth3/data/t1124/venv-ref/bin/python -I -B $R/tt-project/t1377/filter1377.py"
exec "$R/tt-project/harness/bin/fasth3-cpu" bash -c "
  set -euo pipefail
  $PY make $P/make.jsonl
  $PY rows $P/rows.jsonl
  $PY table $P/rows.jsonl $P/make.jsonl > $P/TABLE.part 2> $P/TABLE.err
  mv $P/TABLE.part $P/TABLE.txt
  echo pixel done"
