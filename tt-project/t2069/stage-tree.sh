#!/bin/bash
# Task 2069: stage the tree of one commit of the task's worktree for a device job (host CPUs only, no device).
#   stage-tree.sh <commit>
# Writes /home/smarton/fasth3/data/t2069/tree-<first 12 of the commit>: an unedited `git archive` of the commit,
# plus the file TREE_COMMIT (the full commit id), which drive2069.py records in every row. The worktree itself is
# not touched (git archive only reads). A tree that is staged already is left as it is.
set -euo pipefail
C=${1:?commit}
WT=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t2069
Q=/home/smarton/fasth3/data/t2069
FULL=$(git -C $WT rev-parse --verify --quiet "$C^{commit}") || { echo "stage-tree: no commit $C in $WT"; exit 2; }
T=$Q/tree-${FULL:0:12}
if [ -e $T/TREE_COMMIT ]; then
  [ "$(cat $T/TREE_COMMIT)" = "$FULL" ] || { echo "stage-tree: $T holds $(cat $T/TREE_COMMIT), not $FULL"; exit 3; }
  echo "stage-tree: $T is staged already ($FULL)"; exit 0
fi
[ -e $T ] && { echo "stage-tree: $T exists without TREE_COMMIT (a staging that did not end): remove it first"; exit 3; }
mkdir -p $Q $T.new.$$
git -C $WT archive --format=tar $FULL | tar -x -C $T.new.$$
echo $FULL > $T.new.$$/TREE_COMMIT
for f in pytest.ini conftest.py models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py; do
  [ -e $T.new.$$/$f ] || { echo "stage-tree: $f is not in the archive of $FULL"; exit 3; }
done
mv $T.new.$$ $T
echo "stage-tree: $T ($FULL, $(find $T -type f | wc -l) files)"
