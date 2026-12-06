#!/bin/bash
# Task 1377, RULE-DECODE.txt: still round trips through the authors' VAE on three scenes. CPU only, one fasth3-cpu
# process (4 threads, nice 19). Resumes per window; the table is rewritten after each window.
set -euo pipefail
R=/home/smarton/fasth3/tt-metal
exec "$R/tt-project/harness/bin/fasth3-cpu" /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I -B \
  "$R/tt-project/t1377/encstill1377.py" run
