#!/bin/bash
# t916: the data folder of its blx04 jobs (from prep908.sh). A tree snapshot of ttp/t916-measure-tree (origin/ltx-rt
# 006e48b30d3 merged with #821's Sol schedule head 421b7614fb9: LightX2V's d2 needs H3_SOL_DENSE_STEPS and
# H3_SOL_DENSE_LAYERS, which ltx-rt lacks until #821 lands), links to #772's converted weights and key frames.
# Nothing is converted or built. Run once before chain916.sh; a rerun changes nothing.
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t916; S=/home/smarton/fasth3/data/t772
HEAD_SHA=$(git -C $G rev-parse 3d02500fd168d0f83fbff3cd7f0cda8afbe4204d)
git -C $G/tt-project/worktrees/t772 diff --quiet $HEAD_SHA -- ttnn tt_metal || { echo "head's ttnn/tt_metal differ from the built tree"; exit 3; }
mkdir -p $R/tmp $R/out $R/dit_cache/minimax-h3 $R/keys
if [ "$(cat $R/tree/COMMIT 2>/dev/null)" != $HEAD_SHA ]; then
  rm -rf $R/tree.new; mkdir $R/tree.new
  git -C $G archive $HEAD_SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $R/tree.new
  echo $HEAD_SHA > $R/tree.new/COMMIT
  [ ! -e $R/tree ] || mv $R/tree $R/tree.old.$$
  mv $R/tree.new $R/tree
fi
for e in $S/dit_cache/all/minimax-h3/*; do
  case $(basename $e) in comfy_pruned_*|*hyperflow*) continue;; esac
  [ -e $R/dit_cache/minimax-h3/$(basename $e) ] || ln -s $e $R/dit_cache/minimax-h3/
done
for k in key_first.png key_last.png; do [ -e $R/keys/$k ] || ln -s $S/$k $R/keys/$k; done
echo "prep ok: $R/tree at $(cat $R/tree/COMMIT)"
