#!/bin/bash
# prephf1482.sh: stages the HyperFlow job's caches for runhf1482.sh under /home/smarton/fasth3/data/t1482/hf as
# reflink copies of task 1429's kernel cache (jit) and model cache (dit_cache). CPU only: run through fasth3-cpu.
set -euo pipefail
R=/home/smarton/fasth3/data/t1482/hf; S=/home/smarton/fasth3/data/t1429
mkdir -p $R/tmp $R/out
for d in jit dit_cache; do
  [ -e $R/$d.copied ] || { rm -rf $R/$d; cp -a --reflink=always $S/$d $R/$d; touch $R/$d.copied; }
done
echo "PREPHF1482 ok: $(ls $R | tr '\n' ' ')"
