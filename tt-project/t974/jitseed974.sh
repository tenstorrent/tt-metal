#!/usr/bin/env bash
# t974 kernel cache seed (CPU only): the shared cache /home/smarton/fasth3/data/t772/jit was deleted at about
# 07:09 PST 11-28 (not by this task), so t974's jobs get their own, /home/smarton/fasth3/data/t974/jit, seeded with
# reflink copies (no new disk blocks) of the caches the same build wrote for tasks 960, 962 and 946. Kernel files are
# keyed by content hash: a merge only adds files. Marker: jit.seeded.
set -o pipefail
S=/home/smarton/fasth3/data; K=tt-metal-cache13535927564808533182; T=$S/t974/jit
mkdir -p $T/$K
for t in t960 t962 t946; do
  [ -d $S/$t/jit/$K ] || { echo "no $S/$t/jit/$K"; continue; }
  a=$(date +%s); nice -n 19 cp -a -n --reflink=always $S/$t/jit/$K/. $T/$K/ 2>&1 | tail -3
  echo "$t merged in $(( $(date +%s) - a )) s"
done
echo "kernel dirs $(ls $T/$K/kernels | wc -l)"; date -u '+%F %T UTC' > $S/t974/jit.seeded
