#!/bin/bash
# t772: VBench of a Sol arm against dense for one cell. Scoring goes through harness/bin/fasth3-score (user msg
# 1108: at most 4 scoring processes on blx04, one clip after another), summary and verdicts by
# tt-project/t769/vbsum769.py (#707's rule). Clips: <root>/<cell>/<arm>/<task>_s<seed>.mp4, t2v and fl2v, seeds 0-4;
# a clip that is not there yet is skipped, one with a result is not redone, so it can be rerun as seeds arrive.
# Two runs never score the same clip at once (fasth3-score skips a clip another list is scoring).
# The summary's "ex2" pairs are always missing: t772 has one prompt per task (its tags say ex1).
# Usage: vb772.sh <cell> <arm>...    e.g. vb772.sh lightx2v_f158 hf     (T772_ROOT)
set -o pipefail
P=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t772; R7=/home/smarton/fasth3/data/t707
ROOT=${T772_ROOT:-$R/out}; O=$R/vb; SCORE=$P/tt-project/harness/bin/fasth3-score
export TMPDIR=$R/tmp
CELL=${1:?cell}; shift; [ $# -ge 1 ] || { echo "usage: vb772.sh <cell> <arm>..."; exit 2; }
say() { echo "[vb772 $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')] $*"; }
mkdir -p $O $R/tmp; cd $R || exit 3
L=$O/.list.$$; : > $L
for s in 0 1 2 3 4; do for m in t2v fl2v; do for arm in dense "$@"; do
  f=$ROOT/$CELL/$arm/${m}_s$s.mp4; tag=$CELL.${arm}_${m}_ex1_s$s
  [ -s $f ] && echo "$f $tag - $O/$tag.log" >> $L
done; done; done
$SCORE --list $L; rm -f $L
args=(); for arm in "$@"; do args+=("$CELL.$arm"); done
$P/python_env/bin/python $P/tt-project/t769/vbsum769.py $O $CELL.dense "${args[@]}" > /dev/null 2>&1
for arm in "$@"; do cat $O/vbench_$CELL.$arm.txt; done
