#!/bin/bash
# READY1466
# post1466.sh <label>: the CPU step after task #1466's blx04 job (called by chain1466.sh through harness/bin/fasth3-cpu,
# one process at a time, nice 19). No device, no scoring.
#  1. cmp1466.py writes the per-forward rows of every label that kept a request (the job's label full and, when the
#     time allowed it, srv) to forwards1466.txt and forwards1466.json beside this file.
#  2. look1466.py decodes, with the authors' VAE on CPU (4 threads), the x0 of the first forward that leaves, ours
#     beside the authors', and writes the head crops to /home/smarton/fasth3/data/t1466/look (Addendum 12: the look
#     comes before a number of that forward is quoted). It needs 60 GB of free memory, and says so when it is not there.
#  3. once a request of Addendum 13 is kept (sfed: the picture free, the authors' sound fed; vfed: the reverse):
#     sound1466.py writes sound1466.txt and sound1466.json, dip1466.sh the px rows of the exported clips,
#     looksound1466.py decodes request (a)'s x0 of small forward 7 (p1.6) beside the frames step 2 kept (about 16 min
#     at 4 threads) into /home/smarton/fasth3/data/t1466/look-sound, and sound1466.py then applies Addendum 13's lines.
# Steps 1 and 2 are skipped while forwards1466.json is newer than every free and fed request (their rows are written).
# The exit code is the compare's: a failed look leaves the rows as they are.
D=$(cd "$(dirname "$0")" && pwd)
DATA=/home/smarton/fasth3/data/t1466
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
comfy() { ( cd $DATA/tmp && env -i HOME=$DATA/venv-home PATH=/usr/bin:/bin OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    /home/smarton/fasth3/data/t1125/comfy-venv/bin/python -I -B -u "$@" ); }
rc=0; fresh=1
if [ -s $D/forwards1466.json ] && [ -z "$(find $DATA/out -maxdepth 2 \( -name '*-free.json' -o -name '*-fed.json' \) -newer $D/forwards1466.json 2>/dev/null | head -1)" ]; then
  fresh=0; echo "post1466: forwards1466.json is newer than every free and fed request: steps 1 and 2 are not run again"
else
  $PY -B -u $D/cmp1466.py full srv
  rc=$?
fi
if [ $fresh = 1 ] && [ $rc = 0 ]; then
  free=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
  if [ "${free:-0}" -lt 60 ]; then
    echo "look1466: not run, ${free:-?} GB of memory available, 60 needed"
  else
    mkdir -p $DATA/look $DATA/tmp $DATA/venv-home
    comfy $D/look1466.py auto $DATA/look
    echo "look1466: rc $?"
  fi
fi
if [ -n "$(ls $DATA/out/*/*-sfed.json $DATA/out/*/*-vfed.json 2>/dev/null | head -1)" ]; then  # Addendum 13
  $PY -B -u $D/sound1466.py; src=$?; echo "sound1466 (before the look): rc $src"
  [ $fresh = 1 ] || rc=$src
  bash $D/dip1466.sh; echo "dip1466: rc $?"
  free=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
  if [ ! -s $DATA/out/full/full-sfed.x0.p1.6.video.npy ]; then
    echo "looksound1466: not run, request (a) kept no x0 of small forward 7"
  elif [ "${free:-0}" -lt 60 ]; then
    echo "looksound1466: not run, ${free:-?} GB of memory available, 60 needed"
  else
    mkdir -p $DATA/look-sound $DATA/tmp $DATA/venv-home
    comfy $D/looksound1466.py $DATA/look-sound; echo "looksound1466: rc $?"
  fi
  $PY -B -u $D/sound1466.py; echo "sound1466: rc $?"
fi
exit $rc
