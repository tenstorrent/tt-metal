#!/bin/bash
# t958 (review of #908): the data folder of its blx04 e2e job (from prep908.sh). A tree snapshot of the landing
# head, links to #828's converted weights and key frames. Nothing is converted or built; the binaries are #946's
# built tree, whose ttnn and tt_metal equal the head. Run once before chain958.sh: prep958.sh <head sha>.
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t958; S=/home/smarton/fasth3/data/t828
HEAD_SHA=$(git -C $G rev-parse "${1:?head sha}")
git -C $G/tt-project/worktrees/t946 diff --quiet $HEAD_SHA -- ttnn tt_metal || { echo "head's ttnn/tt_metal differ from the built tree"; exit 3; }
mkdir -p $R/tmp $R/out $R/dit_cache/minimax-h3
if [ "$(cat $R/tree/COMMIT 2>/dev/null)" != $HEAD_SHA ]; then
  rm -rf $R/tree.new; mkdir $R/tree.new
  git -C $G archive $HEAD_SHA models tests tt_py_test_utils_common conftest.py pytest.ini ttnn/tt_lib/_internal/comparison_funcs.py | tar -x -C $R/tree.new
  echo $HEAD_SHA > $R/tree.new/COMMIT
  [ ! -e $R/tree ] || mv $R/tree $R/tree.old.$$
  mv $R/tree.new $R/tree
fi
for e in $S/dit_cache/minimax-h3/*; do
  case $(basename $e) in comfy_pruned_*) continue;; esac
  [ -e $R/dit_cache/minimax-h3/$(basename $e) ] || ln -s $e $R/dit_cache/minimax-h3/
done
[ -e $R/keys ] || ln -s $S/keys $R/keys
echo "prep ok: $R/tree at $(cat $R/tree/COMMIT)"
