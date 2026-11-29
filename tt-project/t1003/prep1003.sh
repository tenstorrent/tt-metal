#!/bin/bash
# t1003: the data folder of its blx04 jobs (from t916/prep916.sh). A tree snapshot of one commit of the task's
# branch (prep1003.sh <commit>, kept as tree-<sha12>), links to #772's converted weights and key frames, and a
# kernel cache seeded with reflink copies of #916's (same build, #941's worktree; kernel files are keyed by content
# hash). Nothing is converted or built: the binaries are #941's built worktree, whose ttnn and tt_metal must equal
# the commit's. A rerun changes nothing.
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project
G=$P/worktrees/t1003; R=/home/smarton/fasth3/data/t1003; S=/home/smarton/fasth3/data/t772; B=$P/worktrees/t941
HEAD_SHA=$(git -C $G rev-parse "${1:?commit}^{commit}"); T=$R/tree-${HEAD_SHA:0:12}
git -C $B diff --quiet $HEAD_SHA -- ttnn tt_metal || { echo "the commit's ttnn/tt_metal differ from the built tree $B"; exit 3; }
git -C $B diff --quiet "$(cat $P/t941/COMMIT.t941)" -- ttnn tt_metal || { echo "$B is not built at its sources"; exit 3; }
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
K=tt-metal-cache13535927564808533182; J=/home/smarton/fasth3/data/t916/jit/$K
if [ ! -e $R/jit.seeded ]; then
  mkdir -p $R/jit/$K
  [ -d $J ] && nice -n 19 cp -a -n --reflink=always $J/. $R/jit/$K/ 2>&1 | tail -3
  echo "kernel dirs $(ls $R/jit/$K/kernels 2>/dev/null | wc -l)"; date -u '+%F %T UTC' > $R/jit.seeded
fi
echo "prep ok: $T at $(cat $T/COMMIT)"
