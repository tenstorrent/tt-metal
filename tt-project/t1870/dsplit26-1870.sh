#!/bin/bash
# t1870 decode split, ON yyz2-d26u08: the authors' fp32 VAE decode of one saved terminal latent with task 1841's
# environment (venv, authors' VAE weights), CPUs 0-7,32-39, nice 19, 16 threads, offline. CPU only.
# Use: dsplit26-1870.sh <arm> [1 = the four frames only]      files: /home/smarton/fasth3-t1870/dsplit/{in,out}/<arm>
set -u
W=/home/smarton/fasth3-t1870/dsplit; E=/home/smarton/fasth3-t1841
ARM=${1:?arm}; ONLY=${2:-0}
mkdir -p $W/home $W/cache $W/tmp $W/out/$ARM || exit 3
exec env -i PATH=$E/venv/bin:/usr/bin:/bin HOME=$W/home HF_HOME=$W/cache XDG_CACHE_HOME=$W/cache TMPDIR=$W/tmp LANG=C.UTF-8 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 THREADS=16 \
  taskset -c 0-7,32-39 nice -n 19 $E/venv/bin/python -u -I $W/bin/dsplit1870.py $W/in/$ARM/vae-latent.npy \
  $E/lane/models/minimax-h3/vae $W/out/$ARM $E/src-flash.commit $ONLY
