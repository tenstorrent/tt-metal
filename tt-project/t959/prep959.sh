#!/bin/bash
# t959: a Python tree snapshot of one commit for its blx04 jobs (from t927's prep927.sh):
# /home/smarton/fasth3/data/t959/tree-<sha12>, a git archive of the commit with its COMMIT file, and our own kernel
# cache, started as a copy of #889's (same build, same TT_METAL_HOME). The binaries are #889's built landing
# worktree (worktrees/t889), whose ttnn and tt_metal must equal the commit's: nothing is built here.
#   prep959.sh <commit>     a rerun changes nothing
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t959; B=$G/tt-project/worktrees/t889
HEAD_SHA=$(git -C $G rev-parse "${1:?commit}^{commit}"); W=$R/tree-${HEAD_SHA:0:12}
git -C $B diff --quiet $HEAD_SHA -- ttnn tt_metal || { echo "the commit's ttnn/tt_metal differ from the built tree"; exit 3; }
mkdir -p $R/tmp
if [ "$(cat $W/COMMIT 2>/dev/null)" != $HEAD_SHA ]; then
  rm -rf $W.new; mkdir $W.new
  git -C $G archive $HEAD_SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new
  echo $HEAD_SHA > $W.new/COMMIT
  mv $W.new $W
fi
if [ ! -d $R/jit ]; then
  rm -rf $R/jit.new; nice -n 19 cp -a /home/smarton/fasth3/data/t889/jit $R/jit.new; mv $R/jit.new $R/jit
fi
echo "prep ok: $W at $(cat $W/COMMIT); kernel cache $R/jit"
