#!/bin/bash
# t769: VBench (CPU only, niced) by #707's method over the quality mp4s of t769 arms (data/t769/out_<arm>_f243: ex1
# and ex2, t2v and fl2v, seeds 0-4; 20 clips per arm). One clip per process (tt-project/t444/vb444.py, 4 torch
# threads each), T769_PAR at a time; the first clip runs alone so nothing races on the weight cache. Clips that
# already have a result are skipped and a clip another instance is on is waited for (flock), so it can be rerun and
# two instances can overlap. It uses #707's VBench venv and weight cache (data/t707), and writes to data/t769/vb.
# Usage: vb769.sh <base arm> <arm>...   then vbsum769.py prints each arm against the base arm.
# T769_VB_WAIT=1: first wait (up to 20 h) until every arm's quality set is complete, so it can be started detached
# while the chain still renders.
set -o pipefail
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t769; R=/home/smarton/fasth3/data/t769; R7=/home/smarton/fasth3/data/t707
V=$R7/vbench_env; O=$R/vb; PAR=${T769_PAR:-6}
export VBENCH_CACHE_DIR=$R7/vbench_cache TORCH_HOME=$R7/vbench_cache/torch_hub HF_HOME=$R7/vbench_cache/hf XDG_CACHE_HOME=$R7/vbench_cache/xdg
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp
say() { echo "[vb769 $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')] $*"; }
[ $# -ge 2 ] || { echo "usage: vb769.sh <base arm> <arm>..."; exit 2; }
mkdir -p $O $R/tmp; cd $R
if [ "${T769_VB_WAIT:-0}" = 1 ]; then
  end=$(( $(date +%s) + 72000 ))
  for arm in "$@"; do
    until [ -e $R/out_${arm}_f243/complete_quality ]; do
      [ "$(date +%s)" -lt $end ] || { say "gave up waiting for $arm's quality set"; exit 4; }
      sleep 60
    done
    say "$arm's quality set is complete"
  done
fi
one() { # one <arm> <tag>
  local arm=$1 tag=$2 f=$R/out_${1}_f243/$2.mp4 t0
  grep -qs '^VB ' $O/${arm}_$tag.log && return 0
  (
    flock 9; t0=$(date +%s)
    grep -qs '^VB ' $O/${arm}_$tag.log && exit 0
    [ -s $f ] || { say "no mp4 for $arm $tag"; exit 1; }
    nice -n 19 $V/bin/python $P/tt-project/t444/vb444.py $f ${arm}_$tag > $O/${arm}_$tag.log 2>&1 9>&-
    grep -qs '^VB ' $O/${arm}_$tag.log && say "$arm $tag done in $(( $(date +%s) - t0 )) s" || { say "$arm $tag FAILED: $(tail -1 $O/${arm}_$tag.log | cut -c1-200)"; exit 1; }
  ) 9> $O/.lock_${arm}_$tag
}
batch() { # every arm, mode, case and seed, PAR at a time
  local s arm m c
  for s in 0 1 2 3 4; do for m in t2v fl2v; do for c in ex1 ex2; do for arm in "$@"; do
    while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n; done
    one $arm ${m}_${c}_s$s &
  done; done; done; done
  wait
}
say "start: arms $*, $PAR at a time"
one $1 t2v_ex1_s0 || { say "the first clip failed: stop"; exit 3; }
batch "$@"
batch "$@"   # one more pass for clips that failed
n=0; for s in 0 1 2 3 4; do for m in t2v fl2v; do for c in ex1 ex2; do for arm in "$@"; do
  grep -qs '^VB ' $O/${arm}_${m}_${c}_s$s.log || n=$((n + 1)); done; done; done; done
say "arms $*: $n clips without a result"
rc=0; [ $n = 0 ] || rc=1
$V/bin/python $D/vbsum769.py $O "$@" || rc=1
exit $rc
