#!/bin/bash
# mktree1488.sh <commit>: task 1488's tree copy of one commit, made the way the tasks before made theirs (t1485's prep):
# the python side of the commit (models tests tt_py_test_utils_common conftest.py pytest.ini) taken from the git objects
# of the task's worktree, with a COMMIT file that holds the full sha. CPU only; nothing is checked out anywhere.
# Leaves /home/smarton/fasth3/data/t1488/tree-<sha12>; a tree that is already there is kept as it is.
set -eo pipefail
G=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1488; Q=/home/smarton/fasth3/data/t1488
SHA=$(git -C $G rev-parse --verify "${1:?commit}^{commit}")
T=$Q/tree-${SHA:0:12}
mkdir -p $Q/tmp $Q/out
if [ ! -e $T/COMMIT ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
[ "$(cat $T/COMMIT)" = "$SHA" ] || { echo "mktree1488: $T holds $(cat $T/COMMIT), not $SHA"; exit 3; }
echo "mktree1488 ok: $T ($(cat $T/COMMIT))"
