#!/bin/bash
# mktree1573.sh <commit>: task 1573's tree copy of one commit, made as t1526/mktree1526.sh makes its own: the python side
# of the commit (models tests tt_py_test_utils_common conftest.py pytest.ini) from the git objects of this task's land
# worktree, with a COMMIT file that holds the full sha. CPU only; nothing is checked out anywhere.
# Leaves /home/smarton/fasth3/data/t1573/tree-<sha12>; a tree that is already there is kept as it is.
set -eo pipefail
G=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1573-land; Q=/home/smarton/fasth3/data/t1573
SHA=$(git -C $G rev-parse --verify "${1:?commit}^{commit}")
T=$Q/tree-${SHA:0:12}
mkdir -p $Q/tmp $Q/out
if [ ! -e $T/COMMIT ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
[ "$(cat $T/COMMIT)" = "$SHA" ] || { echo "mktree1573: $T holds $(cat $T/COMMIT), not $SHA"; exit 3; }
echo "mktree1573 ok: $T ($(cat $T/COMMIT))"
