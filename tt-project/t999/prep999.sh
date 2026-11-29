#!/usr/bin/env bash
# t999 prep (CPU only, no device; from t974's prep974.sh): a tree snapshot of the code under test with the driver in
# it, under /home/smarton/fasth3/data/t999/tree-<sha12>, and our own kernel cache, /home/smarton/fasth3/data/t999/jit,
# a reflink copy (no new disk blocks) of task 974's, which the same build filled for the same three cells.
# A rerun refreshes the driver copy and keeps the rest.
#   prep999.sh <commit>
# Binaries: tt-project/worktrees/t941 (built at tt-project/t941/COMMIT.t941); refused when <commit> differs from
# that build in ttnn/ or tt_metal/. Converted weights: #772's, read in place.
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project; D=$P/t999; R=/home/smarton/fasth3/data/t999; B=$P/worktrees/t941
CODE=$(git -C $G rev-parse --verify "${1:?commit}^{commit}"); BUILD=$(cat $P/t941/COMMIT.t941); T=$R/tree-${CODE:0:12}
[ "$(cat $P/t941/build941.done 2>/dev/null)" = 0 ] || { echo "no finished build in $B"; exit 3; }
git -C $G diff --quiet $BUILD $CODE -- ttnn tt_metal || { echo "build $BUILD differs from $CODE in ttnn/ or tt_metal/"; exit 3; }
git -C $B diff --quiet $BUILD -- ttnn tt_metal || { echo "$B has edits in ttnn/ or tt_metal/ since its build"; exit 3; }
mkdir -p $R/tmp $R/out
if [ "$(cat $T/COMMIT 2>/dev/null)" != $CODE ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $CODE models tests tt_py_test_utils_common conftest.py pytest.ini ttnn/tt_lib/_internal/comparison_funcs.py | tar -x -C $T.new
  echo $CODE > $T.new/COMMIT
  rm -rf $T.old; [ -d $T ] && mv $T $T.old; mv $T.new $T; rm -rf $T.old
fi
put() { cp $D/$1 $2/.$1.new; mv $2/.$1.new $2/$1; }
put test_t999_drive.py $T/models/tt_dit/tests/models/minimax_h3
put fasth3_ab.py $T/models/tt_dit/tests/models/minimax_h3
J=$R/jit; S=/home/smarton/fasth3/data/t974/jit; K=tt-metal-cache13535927564808533182
if [ ! -e $R/jit.seeded ]; then
  [ -d $S/$K/kernels ] || { echo "no kernel cache $S/$K to copy" >&2; exit 3; }
  mkdir -p $J/$K; a=$(date +%s)
  nice -n 19 cp -a -n --reflink=always $S/$K/. $J/$K/
  echo "kernel cache copied in $(( $(date +%s) - a )) s: $(ls $J/$K/kernels | wc -l) kernel dirs"; date -u '+%F %T UTC' > $R/jit.seeded
fi
echo "prep ok: $T at $(cat $T/COMMIT); kernel cache $J"
