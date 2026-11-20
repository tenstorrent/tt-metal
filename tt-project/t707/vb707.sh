#!/bin/bash
# t707: VBench (CPU only, niced) on blx04 over the mp4s of #702's A/B arms hifi2 and lofi: ex1 and ex2, t2v and
# fl2v, seeds 0-2 (data/t702/cmp/videos) and seeds 3-4 (data/t707/cmp/videos, which chain707.sh fetches). 40 clips.
# One clip per process (tt-project/t444/vb444.py, 4 torch threads each), T707_PAR at a time; the first clip runs
# alone so the weight downloads do not race. Clips that already have a result are skipped and a clip another
# instance is on is waited for (flock), so it can be rerun and two instances can overlap.
# Usage: vb707.sh <seed>...   (T707_SUM=1: then write the summary with vbsum707.py)
set -o pipefail
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t707; R=/home/smarton/fasth3/data/t707
V=$R/vbench_env; O=$R/vb; PAR=${T707_PAR:-6}
export VBENCH_CACHE_DIR=$R/vbench_cache TORCH_HOME=$R/vbench_cache/torch_hub HF_HOME=$R/vbench_cache/hf XDG_CACHE_HOME=$R/vbench_cache/xdg
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp
mkdir -p $O $R/tmp; cd $R
say() { echo "[vb707 $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')] $*"; }
src() { local f; for f in /home/smarton/fasth3/data/t702/cmp/videos/$1/$2.mp4 $R/cmp/videos/$1/$2.mp4; do [ -s $f ] && { echo $f; return 0; }; done; return 1; }
one() { # one <arm> <tag>
  local arm=$1 tag=$2 f t0
  grep -qs '^VB ' $O/${arm}_$tag.log && return 0
  (
    flock 9; t0=$(date +%s)
    grep -qs '^VB ' $O/${arm}_$tag.log && exit 0
    f=$(src $arm $tag) || { say "no mp4 for $arm $tag"; exit 1; }
    nice -n 19 $V/bin/python $P/tt-project/t444/vb444.py $f ${arm}_$tag > $O/${arm}_$tag.log 2>&1 9>&-
    grep -qs '^VB ' $O/${arm}_$tag.log && say "$arm $tag done in $(( $(date +%s) - t0 )) s" || { say "$arm $tag FAILED: $(tail -1 $O/${arm}_$tag.log | cut -c1-200)"; exit 1; }
  ) 9> $O/.lock_${arm}_$tag
}
batch() { # batch <seeds...>: every arm, mode and case of these seeds, PAR at a time
  local s arm m c
  for s in "$@"; do for m in t2v fl2v; do for c in ex1 ex2; do for arm in hifi2 lofi; do
    while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n; done
    one $arm ${m}_${c}_s$s &
  done; done; done; done
  wait
}
[ $# -ge 1 ] || { echo "usage: vb707.sh <seed>..."; exit 2; }
say "start: seeds $*, $PAR at a time"
one hifi2 t2v_ex1_s0 || { say "the first clip failed: stop"; exit 3; }
batch "$@"
batch "$@"   # one more pass for clips that failed
n=0; for s in "$@"; do for m in t2v fl2v; do for c in ex1 ex2; do for arm in hifi2 lofi; do
  grep -qs '^VB ' $O/${arm}_${m}_${c}_s$s.log || n=$((n + 1)); done; done; done; done
say "seeds $*: $n clips without a result"
rc=0; [ $n = 0 ] || rc=1
if [ "${T707_SUM:-0}" = 1 ]; then $V/bin/python $D/vbsum707.py $O || rc=1; fi
exit $rc
