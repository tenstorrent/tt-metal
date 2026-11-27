#!/bin/bash
# t731: VBench (CPU only, niced) on blx04 over the mp4s of the ref2v A/B arms hifi2 and lofi: ex1 and ex2, seeds
# 0-4 (data/t731/cmp/videos, which chain731.sh fetches). 20 clips. vb707.sh's method with #707's VBench env and
# model cache, through harness/bin/fasth3-score, one clip after another. Clips
# that already have a result are skipped, so it can be rerun. Then the summary (vbsum731.py) and the reference
# check (ref731.py).
set -o pipefail
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t731; R=/home/smarton/fasth3/data/t731; C=/home/smarton/fasth3/data/t707
O=$R/vb; SCORE=$P/tt-project/harness/bin/fasth3-score   # user msg 1108: scoring only through fasth3-score, one clip after another
export TMPDIR=$R/tmp
mkdir -p $O $R/tmp; cd $R
say() { echo "[vb731 $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')] $*"; }
say "start"
L=$O/.list.$$; : > $L
for s in 0 1 2 3 4; do for c in ex1 ex2; do for arm in hifi2 lofi; do
  tag=ref2v_${c}_s$s
  f=$R/cmp/videos/$arm/$tag.mp4; [ -s $f ] && echo "$f ${arm}_$tag - $O/${arm}_$tag.log" >> $L || say "no mp4 for $arm $tag"
done; done; done
for pass in 1 2; do $SCORE --list $L; done   # the second pass retries the clips that failed
rm -f $L
n=0; for s in 0 1 2 3 4; do for c in ex1 ex2; do for arm in hifi2 lofi; do
  grep -qs '^VB ' $O/${arm}_ref2v_${c}_s$s.log || n=$((n + 1)); done; done; done
say "$n clips without a result"
rc=0; [ $n = 0 ] || rc=1
$P/python_env/bin/python $D/vbsum731.py $O || rc=1
$SCORE --py $D/ref731.py || rc=1
exit $rc
