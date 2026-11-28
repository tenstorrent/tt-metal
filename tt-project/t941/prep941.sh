#!/bin/bash
# t941: the data folder of its blx04 jobs (from prep933.sh): a tree snapshot of one commit of the task's branch
# (prep941.sh <commit>, kept as tree-<sha12>). Weights, key frames and the kernel cache are #772's, read in place.
# Nothing is converted or built. A rerun changes nothing.
set -eo pipefail
G=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t941; R=/home/smarton/fasth3/data/t941
HEAD_SHA=$(git -C $G rev-parse "${1:?commit}^{commit}"); T=$R/tree-${HEAD_SHA:0:12}
git -C ${2:-$G/../t772} diff --quiet $HEAD_SHA -- ttnn tt_metal || { echo "the commit's ttnn/tt_metal differ from the built tree"; exit 3; }
mkdir -p $R/tmp $R/out
if [ "$(cat $T/COMMIT 2>/dev/null)" != $HEAD_SHA ]; then
  rm -rf $T.new; mkdir $T.new
  git -C $G archive $HEAD_SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $HEAD_SHA > $T.new/COMMIT
  mv $T.new $T
fi
echo "prep ok: $T at $(cat $T/COMMIT)"
