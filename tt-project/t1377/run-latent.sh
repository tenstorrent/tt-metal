#!/bin/bash
# Task 1377, latent arms: two decodes of the sign-text tiles (about 1 h each), then the read. CPU only, resumes.
set -euo pipefail
R=/home/smarton/fasth3/tt-metal
P=/home/smarton/fasth3/private/erosmax-pulse-filter
PY="/home/smarton/fasth3/data/t1124/venv-ref/bin/python -I -B $R/tt-project/t1377/latent1377.py"
exec "$R/tt-project/harness/bin/fasth3-cpu" bash -c "
  set -euo pipefail
  $PY decode lz25 lz50
  $PY read $P/rows-latent.json > $P/TABLE-LATENT.part
  mv $P/TABLE-LATENT.part $P/TABLE-LATENT.txt
  echo latent done"
