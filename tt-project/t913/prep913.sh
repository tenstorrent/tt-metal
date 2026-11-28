#!/bin/bash
# t913: snapshot a commit's python tree for the blx04 jobs (the built C++ tree is t764's, same ttnn/tt_metal),
# with the driver and the A/B helper beside it. Usage: prep913.sh <commit>. Rerun after editing the driver.
set -eo pipefail
D=/home/smarton/fasth3/tt-metal/tt-project/t913; R=/home/smarton/fasth3/data/t913
G=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t913
HEAD_SHA=$(git -C $G rev-parse "${1:?commit}")
git -C $G diff --quiet dd353bb06b04 $HEAD_SHA -- ttnn tt_metal || { echo "the commit's ttnn/tt_metal differ from the built tree"; exit 3; }
mkdir -p $R/tmp $R/out
if [ "$(cat $R/tree/COMMIT 2>/dev/null)" != $HEAD_SHA ]; then
  rm -rf $R/tree.new; mkdir $R/tree.new
  git -C $G archive $HEAD_SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $R/tree.new
  echo $HEAD_SHA > $R/tree.new/COMMIT
  [ ! -e $R/tree ] || mv $R/tree $R/tree.old.$$
  mv $R/tree.new $R/tree
fi
cp $D/test_t913_drive.py $D/fasth3_ab.py $R/tree/models/tt_dit/tests/models/minimax_h3/
# kernel cache: hard links of t903's, so the decode's programs are not rebuilt
[ -d $R/jit ] || cp -al /home/smarton/fasth3/data/t903/jit $R/jit
echo "snapshot $(cat $R/tree/COMMIT) at $R/tree"
