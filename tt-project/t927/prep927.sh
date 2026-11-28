#!/bin/bash
# t927: a Python tree snapshot of one commit for its blx04 jobs (from t923's prep923.sh):
# /home/smarton/fasth3/data/t927/tree-<sha12>, a git archive of the commit with its COMMIT file. The binaries are
# #772's built tree (worktrees/t772), whose ttnn and tt_metal must equal the commit's: nothing is built here.
#   prep927.sh <commit>     a rerun changes nothing
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t927
HEAD_SHA=$(git -C $G rev-parse "${1:?commit}^{commit}"); W=$R/tree-${HEAD_SHA:0:12}
git -C $G/tt-project/worktrees/t772 diff --quiet $HEAD_SHA -- ttnn tt_metal || { echo "the commit's ttnn/tt_metal differ from the built tree"; exit 3; }
mkdir -p $R/tmp
if [ "$(cat $W/COMMIT 2>/dev/null)" != $HEAD_SHA ]; then
  rm -rf $W.new; mkdir $W.new
  git -C $G archive $HEAD_SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new
  echo $HEAD_SHA > $W.new/COMMIT
  mv $W.new $W
fi
echo "prep ok: $W at $(cat $W/COMMIT)"
