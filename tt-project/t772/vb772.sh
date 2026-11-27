#!/bin/bash
# t772: VBench (CPU only, niced) of a Sol arm against dense for one cell, through the existing drivers: one clip per
# process with tt-project/t444/vb444.py (#707's VBench venv and weight cache, data/t707), summary and verdicts by
# tt-project/t769/vbsum769.py (#707's rule). Clips: <root>/<cell>/<arm>/<task>_s<seed>.mp4, t2v and fl2v, seeds 0-4;
# a clip that is not there yet is skipped, one with a result is not redone, so it can be rerun as seeds arrive.
# A clip in work holds <tag>.lock (a directory) so two runs never score the same clip; a killed run leaves it:
# remove it to redo that clip.
# The summary's "ex2" pairs are always missing: t772 has one prompt per task (its tags say ex1).
# Usage: vb772.sh <cell> <arm>...    e.g. vb772.sh lightx2v_f158 hf     (T772_ROOT, T772_PAR default 4)
set -o pipefail
P=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t772; R7=/home/smarton/fasth3/data/t707
ROOT=${T772_ROOT:-$R/out}; V=$R7/vbench_env; O=$R/vb; PAR=${T772_PAR:-4}
export VBENCH_CACHE_DIR=$R7/vbench_cache TORCH_HOME=$R7/vbench_cache/torch_hub HF_HOME=$R7/vbench_cache/hf XDG_CACHE_HOME=$R7/vbench_cache/xdg
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp
CELL=${1:?cell}; shift; [ $# -ge 1 ] || { echo "usage: vb772.sh <cell> <arm>..."; exit 2; }
say() { echo "[vb772 $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')] $*"; }
mkdir -p $O $R/tmp; cd $R || exit 3
one() { # one <arm> <task> <seed>
  local f=$ROOT/$CELL/$1/$2_s$3.mp4 tag=$CELL.$1_$2_ex1_s$3 t0
  [ -s $f ] || return 0
  grep -qs '^VB ' $O/$tag.log && return 0
  mkdir $O/$tag.lock 2>/dev/null || return 0
  t0=$(date +%s)
  nice -n 19 $V/bin/python $P/tt-project/t444/vb444.py $f $tag > $O/$tag.log 2>&1
  if grep -qs '^VB ' $O/$tag.log; then say "$tag done in $(( $(date +%s) - t0 )) s"; else say "$tag FAILED: $(tail -1 $O/$tag.log | cut -c1-200)"; rmdir $O/$tag.lock; fi
}
one dense t2v 0   # alone first: nothing races on the weight cache
for s in 0 1 2 3 4; do for m in t2v fl2v; do for arm in dense "$@"; do
  while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n; done
  one $arm $m $s &
done; done; done; wait
args=(); for arm in "$@"; do args+=("$CELL.$arm"); done
$V/bin/python $P/tt-project/t769/vbsum769.py $O $CELL.dense "${args[@]}" > /dev/null 2>&1
for arm in "$@"; do cat $O/vbench_$CELL.$arm.txt; done
