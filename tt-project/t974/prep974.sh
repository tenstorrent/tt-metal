#!/usr/bin/env bash
# t974 prep (CPU only, no device): a tree snapshot of the code under test with the driver in it, under
# /home/smarton/fasth3/data/t974/tree-<sha12>. A rerun refreshes the driver copy and keeps the rest.
#   prep974.sh <commit>
# Binaries: tt-project/worktrees/t941 (built at tt-project/t941/COMMIT.t941); refused when <commit> differs from
# that build in ttnn/ or tt_metal/. Converted weights: #772's, read in place. Kernel cache: our own (jitseed974.sh).
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project; D=$P/t974; R=/home/smarton/fasth3/data/t974; B=$P/worktrees/t941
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
put test_t974_drive.py $T/models/tt_dit/tests/models/minimax_h3
put fasth3_ab.py $T/models/tt_dit/tests/models/minimax_h3
J=$R/jit; [ -e $R/jit.seeded ] && [ -d $J/tt-metal-cache13535927564808533182/kernels ] || { echo "no kernel cache $J: run jitseed974.sh" >&2; exit 3; }
echo "prep ok: $T at $(cat $T/COMMIT); kernel cache $J"
