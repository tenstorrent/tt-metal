#!/bin/bash
# t960: the data folder of its blx04 jobs (from t933's prep933.sh and t959's prep959.sh). A tree snapshot of one
# commit (prep960.sh <commit>, kept as tree-<sha12>), links to #828's converted weights and key frames, a leaf of
# links to sulphur's converted 10Eros-Max Mystic weights (v1tm; read in place, nothing is written on sulphur's side:
# the leaf directory and its cache_dict.json are ours), and our own kernel cache, started as a copy of #959's (same
# build, #889's worktree). Nothing is converted or built. A rerun changes nothing.
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t960; S=/home/smarton/fasth3/data/t828; B=$G/tt-project/worktrees/t889
M=/home/sulphur/tt_dit_cache/minimax-h3-v1/minimax-h3/comfy_pruned_v1tm_40222982784_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
HEAD_SHA=$(git -C $G rev-parse "${1:?commit}^{commit}"); T=$R/tree-${HEAD_SHA:0:12}
git -C $B diff --quiet $HEAD_SHA -- ttnn tt_metal || { echo "the commit's ttnn/tt_metal differ from the built tree"; exit 3; }
mkdir -p $R/tmp $R/out $R/dit_cache/minimax-h3
if [ "$(cat $T/COMMIT 2>/dev/null)" != $HEAD_SHA ]; then
  rm -rf $T.new; mkdir $T.new
  git -C $G archive $HEAD_SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $HEAD_SHA > $T.new/COMMIT
  mv $T.new $T
fi
E=$R/dit_cache/minimax-h3
for e in $S/dit_cache/minimax-h3/*; do
  [ -e $E/$(basename $e) ] || ln -s $e $E/
done
L=$E/comfy_pruned_v1tm_40222982784_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
if [ ! -e $L/cache_dict.json ]; then
  [ -r $M/cache_dict.json ] || { echo "no Mystic leaf at $M"; exit 3; }
  mkdir -p $L
  for f in $M/*; do [ "$(basename $f)" = cache_dict.json ] || ln -sf $f $L/; done
  cp $M/cache_dict.json $L/cache_dict.json
fi
[ -e $R/keys ] || ln -s $S/keys $R/keys
if [ ! -d $R/jit ]; then
  rm -rf $R/jit.new; nice -n 19 cp -a /home/smarton/fasth3/data/t959/jit $R/jit.new; mv $R/jit.new $R/jit
fi
echo "prep ok: $T at $(cat $T/COMMIT); Mystic leaf $(ls $L | wc -l) files; kernel cache $R/jit"
