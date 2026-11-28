#!/bin/bash
# t939 (continues t903, head rebased onto ltx-rt): build the device job's own tree (CPU only, run once before the submit): a snapshot of the task head's
# models/ and tests/ in /home/smarton/fasth3/data/t903/tree with the driver copied in, so later commits in the
# worktree cannot change what the job measures. The kernel cache is hard links of t856's (same built tree, t764).
set -eo pipefail
D=/home/smarton/fasth3/tt-metal/tt-project/t903; R=/home/smarton/fasth3/data/t903
G=/home/smarton/fasth3/tt-metal
HEAD_SHA=f11afab3e39ba7af7367f01aa1db350e2d507685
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
