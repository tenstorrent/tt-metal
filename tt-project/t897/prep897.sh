#!/bin/bash
# t897: the snapshot of the fix head for its one 6 s e2e job; prep864.sh with the head, tree and data folder changed.
# The driver and the base joining module are t864's; the kernel cache is hard links of t864's.
set -eo pipefail
D=/home/smarton/fasth3/tt-metal/tt-project/t864; R=/home/smarton/fasth3/data/t897
G=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t897
HEAD_SHA=d61da8794a202bd0a60b4ef9c094c0498d4a591c; BASE_SHA=98bac7b10f3e57d1ab7bf98a7897f5a364b02bc9
T=models/tt_dit/models/vae/minimax_h3
git -C $G diff --quiet dd353bb06b04 $HEAD_SHA -- ttnn tt_metal || { echo "head's ttnn/tt_metal differ from the built tree"; exit 3; }
git -C $G show $BASE_SHA:$T/temporal_minimax_h3.py | cmp - $D/temporal_base.py || { echo "temporal_base.py is not the base commit's"; exit 3; }
mkdir -p $R/tmp $R/out
if [ "$(cat $R/tree/COMMIT 2>/dev/null)" != $HEAD_SHA ]; then
  rm -rf $R/tree.new; mkdir $R/tree.new
  git -C $G archive $HEAD_SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $R/tree.new
  echo $HEAD_SHA > $R/tree.new/COMMIT
  [ ! -e $R/tree ] || mv $R/tree $R/tree.old.$$
  mv $R/tree.new $R/tree
fi
cp $D/temporal_base.py $R/tree/$T/temporal_base_t864.py
cp $D/test_t864_drive.py $R/tree/models/tt_dit/tests/models/minimax_h3/test_t864_drive.py
[ -d $R/jit ] || cp -al /home/smarton/fasth3/data/t864/jit $R/jit
echo "prep ok: $R/tree at $(cat $R/tree/COMMIT)"
