#!/bin/bash
# t924: snapshot the Python tree of <commit> for the device jobs (no build: the change is Python only, and the jobs
# run on task 772's built tree, which must have the same ttnn/tt_metal sources). Usage: prep924.sh <commit>
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t924
sha=$(git -C $G rev-parse "${1:?commit}")
git -C $G/tt-project/worktrees/t772 diff --quiet $sha -- ttnn tt_metal || { echo "t772's tree differs from $sha in ttnn/tt_metal"; exit 3; }
mkdir -p $R/tmp $R/out $R/ref
if [ "$(cat $R/tree/COMMIT 2>/dev/null)" != "$sha" ]; then
  rm -rf $R/tree.new; mkdir $R/tree.new
  git -C $G archive $sha models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $R/tree.new
  echo $sha > $R/tree.new/COMMIT
  [ ! -e $R/tree ] || mv $R/tree $R/tree.old.$$
  mv $R/tree.new $R/tree
fi
echo "tree $(cat $R/tree/COMMIT) at $R/tree"
