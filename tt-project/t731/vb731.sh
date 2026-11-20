#!/bin/bash
# t731: VBench (CPU only, niced) on blx04 over the mp4s of the ref2v A/B arms hifi2 and lofi: ex1 and ex2, seeds
# 0-4 (data/t731/cmp/videos, which chain731.sh fetches). 20 clips. vb707.sh's method with #707's VBench env and
# model cache: one clip per process (tt-project/t444/vb444.py, 4 torch threads each), T731_PAR at a time. Clips
# that already have a result are skipped, so it can be rerun. Then the summary (vbsum731.py) and the reference
# check (ref731.py).
set -o pipefail
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t731; R=/home/smarton/fasth3/data/t731; C=/home/smarton/fasth3/data/t707
V=$C/vbench_env; O=$R/vb; PAR=${T731_PAR:-6}
export VBENCH_CACHE_DIR=$C/vbench_cache TORCH_HOME=$C/vbench_cache/torch_hub HF_HOME=$C/vbench_cache/hf XDG_CACHE_HOME=$C/vbench_cache/xdg
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp
mkdir -p $O $R/tmp; cd $R
say() { echo "[vb731 $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')] $*"; }
one() { # one <arm> <tag>
  local arm=$1 tag=$2 f=$R/cmp/videos/$1/$2.mp4 t0
  grep -qs '^VB ' $O/${arm}_$tag.log && return 0
  (
    flock 9; t0=$(date +%s)
    grep -qs '^VB ' $O/${arm}_$tag.log && exit 0
    [ -s $f ] || { say "no mp4 for $arm $tag"; exit 1; }
    nice -n 19 $V/bin/python $P/tt-project/t444/vb444.py $f ${arm}_$tag > $O/${arm}_$tag.log 2>&1 9>&-
    grep -qs '^VB ' $O/${arm}_$tag.log && say "$arm $tag done in $(( $(date +%s) - t0 )) s" || { say "$arm $tag FAILED: $(tail -1 $O/${arm}_$tag.log | cut -c1-200)"; exit 1; }
  ) 9> $O/.lock_${arm}_$tag
}
batch() { # every arm, case and seed, PAR at a time
  local s arm c
  for s in 0 1 2 3 4; do for c in ex1 ex2; do for arm in hifi2 lofi; do
    while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n; done
    one $arm ref2v_${c}_s$s &
  done; done; done
  wait
}
say "start: $PAR at a time"
one hifi2 ref2v_ex1_s0 || { say "the first clip failed: stop"; exit 3; }
batch
batch   # one more pass for clips that failed
n=0; for s in 0 1 2 3 4; do for c in ex1 ex2; do for arm in hifi2 lofi; do
  grep -qs '^VB ' $O/${arm}_ref2v_${c}_s$s.log || n=$((n + 1)); done; done; done
say "$n clips without a result"
rc=0; [ $n = 0 ] || rc=1
$V/bin/python $D/vbsum731.py $O || rc=1
nice -n 19 $V/bin/python $D/ref731.py || rc=1
exit $rc
