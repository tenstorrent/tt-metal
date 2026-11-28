#!/usr/bin/env bash
# t916 kernel cache seed (CPU only): the shared cache /home/smarton/fasth3/data/t772/jit was deleted at 07:08 PST
# 11-28 (task 975's disk clean-up), so t916's job gets its own, /home/smarton/fasth3/data/t916/jit, seeded with
# reflink copies (no new disk blocks) of the caches the same build (#941's worktree) wrote for tasks 974, 977, 960,
# 962 and 946 (the way of t974/jitseed974.sh). Kernel files are keyed by content hash: a merge only adds files.
# Marker: jit.seeded.
set -o pipefail
S=/home/smarton/fasth3/data; K=tt-metal-cache13535927564808533182; T=$S/t916/jit
mkdir -p $T/$K
for t in t974 t977 t960 t962 t946; do
  [ -d $S/$t/jit/$K ] || { echo "no $S/$t/jit/$K"; continue; }
  a=$(date +%s); nice -n 19 cp -a -n --reflink=always $S/$t/jit/$K/. $T/$K/ 2>&1 | tail -3
  echo "$t merged in $(( $(date +%s) - a )) s"
done
echo "kernel dirs $(ls $T/$K/kernels | wc -l)"; date -u '+%F %T UTC' > $S/t916/jit.seeded
