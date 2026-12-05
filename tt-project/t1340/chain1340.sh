#!/bin/bash
# task #1340: the CPU decodes (authors' VAE, only the tiles of the two windows) and their wobble reads, one process
# at a time through fasth3-cpu (4 threads, nice 19).  Stages already written are skipped, so a relaunch resumes.
set -u
R=/home/smarton/fasth3/tt-metal
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
CPU=$R/tt-project/harness/bin/fasth3-cpu
P=/home/smarton/fasth3/private/erosmax-wobble-pulse
O=/home/smarton/fasth3/data/t1340
export HF_HUB_OFFLINE=1
for s in ${STAGES:-check still own-text ramp-text ramp-leaves own-leaves}; do
  "$CPU" "$PY" -I -B "$R/tt-project/t1340/pulse1340.py" decode "$s" || { echo "stage $s failed"; exit 1; }
  [ "$s" = check ] && continue
  [ -e "$P/rows-$s.json" ] || "$CPU" env WOBBLE_SCALE=y "$PY" -I -B "$R/tt-project/t1320/wobble1320.py" read "$P/rows-$s.json" "$s=$O/$s.yuv" || { echo "read $s failed"; exit 1; }
  echo "STAGE-DONE $s $(date +%H:%M:%S)"
done
echo CHAIN-DONE
