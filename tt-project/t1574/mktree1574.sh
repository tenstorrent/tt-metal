#!/bin/bash
# mktree1574.sh <commit>: task 1574's tree copy of one commit, made the way task 1488 made its own (mktree1488.sh):
# the python side of the commit (models tests tt_py_test_utils_common conftest.py pytest.ini) taken from the git objects
# of the task's land worktree, with a COMMIT file that holds the full sha. CPU only; nothing is checked out anywhere.
# Leaves /home/smarton/fasth3/data/t1526/tree-<sha12>; a tree that is already there is kept as it is.
set -eo pipefail
G=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1574-land; Q=/home/smarton/fasth3/data/t1526
SHA=$(git -C $G rev-parse --verify "${1:?commit}^{commit}")
T=$Q/tree-${SHA:0:12}
mkdir -p $Q/tmp $Q/out
if [ ! -e $T/COMMIT ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
[ "$(cat $T/COMMIT)" = "$SHA" ] || { echo "mktree1574: $T holds $(cat $T/COMMIT), not $SHA"; exit 3; }
echo "mktree1574 ok: $T ($(cat $T/COMMIT))"
