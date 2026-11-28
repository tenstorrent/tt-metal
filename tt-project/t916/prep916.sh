#!/bin/bash
# t916: the data folder of its blx04 job. A tree snapshot of one commit of the task's branch (prep916.sh <commit>,
# kept as tree-<sha12>), links to #772's converted weights and key frames. Nothing is converted or built: the
# binaries are #941's built worktree, whose ttnn and tt_metal must equal the commit's. A rerun changes nothing.
set -eo pipefail
G=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t916; R=/home/smarton/fasth3/data/t916; S=/home/smarton/fasth3/data/t772
B=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t941
HEAD_SHA=$(git -C $G rev-parse "${1:?commit}^{commit}"); T=$R/tree-${HEAD_SHA:0:12}
git -C $B diff --quiet $HEAD_SHA -- ttnn tt_metal || { echo "the commit's ttnn/tt_metal differ from the built tree $B"; exit 3; }
git -C $B diff --quiet "$(cat $G/../../t941/COMMIT.t941)" -- ttnn tt_metal || { echo "$B is not built at its sources"; exit 3; }
mkdir -p $R/tmp $R/out $R/dit_cache/minimax-h3 $R/keys
if [ "$(cat $T/COMMIT 2>/dev/null)" != $HEAD_SHA ]; then
  rm -rf $T.new; mkdir $T.new
  git -C $G archive $HEAD_SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $HEAD_SHA > $T.new/COMMIT
  mv $T.new $T
fi
for e in $S/dit_cache/all/minimax-h3/*; do
  case $(basename $e) in comfy_pruned_*|*hyperflow*) continue;; esac
  [ -e $R/dit_cache/minimax-h3/$(basename $e) ] || ln -s $e $R/dit_cache/minimax-h3/
done
for k in key_first.png key_last.png; do [ -e $R/keys/$k ] || ln -s $S/$k $R/keys/$k; done
echo "prep ok: $T at $(cat $T/COMMIT)"
