#!/bin/bash
# t707: VBench (CPU only, niced) on blx04 over the mp4s of #702's A/B arms hifi2 and lofi: ex1 and ex2, t2v and
# fl2v, seeds 0-2 (data/t702/cmp/videos) and seeds 3-4 (data/t707/cmp/videos, which chain707.sh fetches). 40 clips.
# Scoring goes through harness/bin/fasth3-score, one clip after another. Clips that already have a result are
# skipped, and so is a clip another instance is scoring, so it can be rerun and two instances can overlap.
# Usage: vb707.sh <seed>...   (T707_SUM=1: then write the summary with vbsum707.py)
set -o pipefail
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t707; R=/home/smarton/fasth3/data/t707
O=$R/vb; SCORE=$P/tt-project/harness/bin/fasth3-score   # user msg 1108: scoring only through fasth3-score, one clip after another
export TMPDIR=$R/tmp
mkdir -p $O $R/tmp; cd $R
say() { echo "[vb707 $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')] $*"; }
src() { local f; for f in /home/smarton/fasth3/data/t702/cmp/videos/$1/$2.mp4 $R/cmp/videos/$1/$2.mp4; do [ -s $f ] && { echo $f; return 0; }; done; return 1; }
[ $# -ge 1 ] || { echo "usage: vb707.sh <seed>..."; exit 2; }
say "start: seeds $*"
L=$O/.list.$$; : > $L
for s in "$@"; do for m in t2v fl2v; do for c in ex1 ex2; do for arm in hifi2 lofi; do
  tag=${m}_${c}_s$s
  f=$(src $arm $tag) && echo "$f ${arm}_$tag - $O/${arm}_$tag.log" >> $L || say "no mp4 for $arm $tag"
done; done; done; done
for pass in 1 2; do $SCORE --list $L; done   # the second pass retries the clips that failed
rm -f $L
n=0; for s in "$@"; do for m in t2v fl2v; do for c in ex1 ex2; do for arm in hifi2 lofi; do
  grep -qs '^VB ' $O/${arm}_${m}_${c}_s$s.log || n=$((n + 1)); done; done; done; done
say "seeds $*: $n clips without a result"
rc=0; [ $n = 0 ] || rc=1
if [ "${T707_SUM:-0}" = 1 ]; then $P/python_env/bin/python $D/vbsum707.py $O || rc=1; fi
exit $rc
