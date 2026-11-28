#!/bin/bash
# t966: the data folder of its one blx04 job (from t960's prep960.sh). A tree snapshot of one commit
# (prep966.sh <commit>, kept as tree-<sha12>) and our own kernel cache, started as a copy of #960's (same build,
# #889's worktree; it holds ref2va kernels). Nothing is converted or built. A rerun changes nothing.
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t966; B=$G/tt-project/worktrees/t889
HEAD_SHA=$(git -C $G rev-parse "${1:?commit}^{commit}"); T=$R/tree-${HEAD_SHA:0:12}
git -C $B diff --quiet $HEAD_SHA -- ttnn tt_metal || { echo "the commit's ttnn/tt_metal differ from the built tree"; exit 3; }
mkdir -p $R/tmp $R/out
if [ "$(cat $T/COMMIT 2>/dev/null)" != $HEAD_SHA ]; then
  rm -rf $T.new; mkdir $T.new
  git -C $G archive $HEAD_SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $HEAD_SHA > $T.new/COMMIT
  mv $T.new $T
fi
if [ ! -d $R/jit ]; then
  rm -rf $R/jit.new; nice -n 19 cp -a /home/smarton/fasth3/data/t960/jit $R/jit.new; mv $R/jit.new $R/jit
fi
echo "prep ok: $T at $(cat $T/COMMIT); kernel cache $R/jit"
