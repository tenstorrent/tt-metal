#!/bin/bash
# t2075, ON yyz2-d26u08: the authors' fp32 VAE decode of the first chunks of one saved latent (awin2075.py) with task
# 1876's venv (torch 2.14 cpu, diffusers 0.40.0 with the authors' VAE module) and the VAE weights task 1917 staged,
# both read only. CPUs 0-7,32-39, nice 19, 16 threads, offline. CPU only, no device.
# Use: awin26-2075.sh <arm> <chunks>      files: /home/smarton/fasth3-t2075/{in,out}/<arm>
set -u
W=/home/smarton/fasth3-t2075; V=/home/smarton/fasth3-t1876/venv; VAE=/home/smarton/fasth3-t1917/lane/models/minimax-h3/vae
ARM=${1:?arm}; N=${2:?chunks}
mkdir -p $W/home $W/cache $W/tmp $W/out/$ARM || exit 3
exec env -i PATH=$V/bin:/usr/bin:/bin HOME=$W/home HF_HOME=$W/cache XDG_CACHE_HOME=$W/cache TMPDIR=$W/tmp LANG=C.UTF-8 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 \
  taskset -c 0-7,32-39 nice -n 19 $V/bin/python -u -I $W/bin/awin2075.py $W/in/$ARM/vae-latent.npy $VAE $W/out/$ARM $N 16
