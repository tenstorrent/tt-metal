#!/bin/bash
# t939 re-check of the fixed head (b87c0f5f5f0: the VAE drops its kept host tensors at each decode's end): as prep939.sh, build the device job's own tree (CPU only, run once before the submit): a snapshot of that head's
# models/ and tests/ in /home/smarton/fasth3/data/t903/tree with the driver copied in, so later commits in the
# worktree cannot change what the job measures. The kernel cache is hard links of t856's (same built tree, t764).
set -eo pipefail
D=/home/smarton/fasth3/tt-metal/tt-project/t903; R=/home/smarton/fasth3/data/t903
G=/home/smarton/fasth3/tt-metal
HEAD_SHA=b87c0f5f5f0ead917df152d9520ddd48d527e14f
git -C $G diff --quiet dd353bb06b04 $HEAD_SHA -- ttnn tt_metal || { echo "head's ttnn/tt_metal differ from the built tree"; exit 3; }
mkdir -p $R/tmp $R/out
if [ "$(cat $R/tree/COMMIT 2>/dev/null)" != $HEAD_SHA ]; then
  rm -rf $R/tree.new; mkdir $R/tree.new
  git -C $G archive $HEAD_SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $R/tree.new
  echo $HEAD_SHA > $R/tree.new/COMMIT
  [ ! -e $R/tree ] || mv $R/tree $R/tree.old.$$
  mv $R/tree.new $R/tree
fi
cp $D/test_t903_drive.py $R/tree/models/tt_dit/tests/models/minimax_h3/test_t903_drive.py
[ -d $R/jit ] || cp -al /home/smarton/fasth3/data/t856/jit $R/jit
echo "prep ok: $R/tree at $(cat $R/tree/COMMIT)"
