#!/bin/bash
# t927: a Python tree snapshot of one commit for its blx04 jobs (from t923's prep923.sh):
# /home/smarton/fasth3/data/t927/tree-<sha12>, a git archive of the commit with its COMMIT file. The binaries are
# #889's built tree (worktrees/t889, as task 959's landing jobs), whose ttnn and tt_metal must equal the commit's:
# nothing is built here. Kernel cache: our own copy of task 959's (it holds the step cache's programs).
#   prep927.sh <commit>     a rerun changes nothing
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t927
HEAD_SHA=$(git -C $G rev-parse "${1:?commit}^{commit}"); W=$R/tree-${HEAD_SHA:0:12}
B=$G/tt-project/worktrees/t889; BUILD=$(cat $G/tt-project/t889/COMMIT.build)
git -C $B diff --quiet $HEAD_SHA -- ttnn tt_metal || { echo "the commit's ttnn/tt_metal differ from the built tree"; exit 3; }
git -C $B diff --quiet $BUILD $HEAD_SHA -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "the build ($BUILD) differs from the commit in host code"; exit 3; }
mkdir -p $R/tmp
if [ "$(cat $W/COMMIT 2>/dev/null)" != $HEAD_SHA ]; then
  rm -rf $W.new; mkdir $W.new
  git -C $G archive $HEAD_SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new
  echo $HEAD_SHA > $W.new/COMMIT
  mv $W.new $W
fi
if [ ! -d $R/jit ]; then
  rm -rf $R/jit.new; nice -n 19 cp -a /home/smarton/fasth3/data/t959/jit $R/jit.new; mv $R/jit.new $R/jit
fi
echo "prep ok: $W at $(cat $W/COMMIT); kernel cache $R/jit"
