#!/bin/bash
# t2080 step C, ON yyz2-d26u08: the authors' fp32 VAE decode of job 432's latents with the chunk grid moved
# (awinC2080.py: s0 control, s1, s2, u = un-chunked), one after the other. Venv of task 1876 and VAE weights of task
# 1917, both read only. CPUs 0-7,32-39, nice 19, 16 threads, offline. CPU only, no device. Nothing runs past 21:00 PST.
set -u
W=/home/smarton/fasth3-t2080; V=/home/smarton/fasth3-t1876/venv; VAE=/home/smarton/fasth3-t1917/lane/models/minimax-h3/vae
mkdir -p $W/home $W/cache $W/tmp $W/out || exit 3
rc=0
for a in "s0 4" "s1 4" "s2 4" "u 20,17,12"; do
  set -- $a
  [ -e $W/out/$1/DONE ] && continue
  left=$(( $(TZ=Etc/GMT+8 date -d "today 21:00" +%s) - $(date +%s) ))
  [ $left -lt 600 ] && { echo "too close to 21:00 PST: $1 not started"; exit 75; }
  env -i PATH=$V/bin:/usr/bin:/bin HOME=$W/home HF_HOME=$W/cache XDG_CACHE_HOME=$W/cache TMPDIR=$W/tmp LANG=C.UTF-8 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 \
    timeout $left taskset -c 0-7,32-39 nice -n 19 $V/bin/python -u -I $W/bin/awinC2080.py $W/in/v6/lat24.npy $VAE $W/out/$1 $1 $2 16 || rc=$?
done
exit $rc
