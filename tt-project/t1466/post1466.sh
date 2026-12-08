#!/bin/bash
# READY1466
# post1466.sh <label>: the CPU step after task #1466's blx04 job (called by chain1466.sh through harness/bin/fasth3-cpu,
# one process at a time, nice 19). No device, no scoring.
#  1. cmp1466.py writes the per-forward rows of every label that kept a request (the job's label full and, when the
#     time allowed it, srv) to forwards1466.txt and forwards1466.json beside this file.
#  2. look1466.py decodes, with the authors' VAE on CPU (4 threads), the x0 of the first forward that leaves, ours
#     beside the authors', and writes the head crops to /home/smarton/fasth3/data/t1466/look (Addendum 12: the look
#     comes before a number of that forward is quoted). It needs 60 GB of free memory, and says so when it is not there.
# The exit code is the compare's: a failed look leaves the rows as they are.
D=$(cd "$(dirname "$0")" && pwd)
DATA=/home/smarton/fasth3/data/t1466
/home/smarton/fasth3/tt-metal/python_env/bin/python -B -u $D/cmp1466.py full srv
rc=$?
if [ $rc = 0 ]; then
  free=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
  if [ "${free:-0}" -lt 60 ]; then
    echo "look1466: not run, ${free:-?} GB of memory available, 60 needed"
  else
    mkdir -p $DATA/look $DATA/tmp $DATA/venv-home
    ( cd $DATA/tmp && env -i HOME=$DATA/venv-home PATH=/usr/bin:/bin OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        /home/smarton/fasth3/data/t1125/comfy-venv/bin/python -I -B -u $D/look1466.py auto $DATA/look )
    echo "look1466: rc $?"
  fi
fi
exit $rc
