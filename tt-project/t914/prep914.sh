#!/bin/bash
# t914: the data folder of its blx04 jobs (from prep908.sh). Two tree snapshots: `tree` at this task's code head
# (the VAE-only arms) and `tree-hf` at #880's branch head, the one #908's HyperFlow jobs ran (the latent dump only:
# its latents feed the VAE-only arms). Links to #828's converted weights. Nothing is converted or built.
# Run once before chain914.sh; a rerun changes nothing.
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t914; S=/home/smarton/fasth3/data/t828
snap() {  # <folder> <commit>
  local sha; sha=$(git -C $G rev-parse $2)
  git -C $G/tt-project/worktrees/t772 diff --quiet $sha -- ttnn tt_metal || { echo "$2: ttnn/tt_metal differ from the built tree"; exit 3; }
  if [ "$(cat $R/$1/COMMIT 2>/dev/null)" != $sha ]; then
    rm -rf $R/$1.new; mkdir $R/$1.new
    git -C $G archive $sha models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $R/$1.new
    echo $sha > $R/$1.new/COMMIT
    [ ! -e $R/$1 ] || mv $R/$1 $R/$1.old.$$
    mv $R/$1.new $R/$1
  fi
  echo "prep ok: $R/$1 at $(cat $R/$1/COMMIT)"
}
mkdir -p $R/tmp $R/out $R/lat $R/dit_cache/minimax-h3
snap tree ${1:-b536d7a455f}
snap tree-hf 086ce4e995d
for e in $S/dit_cache/minimax-h3/*; do
  case $(basename $e) in comfy_pruned_*) continue;; esac
  [ -e $R/dit_cache/minimax-h3/$(basename $e) ] || ln -s $e $R/dit_cache/minimax-h3/
done
