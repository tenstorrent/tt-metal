#!/bin/bash
# t933: the data folder of its blx04 jobs (from prep908.sh). A tree snapshot of one commit of the task's branch
# (prep933.sh <commit>, kept as tree-<sha12>), links to #828's converted weights and key frames, and a leaf of links
# to sulphur's converted 10Eros-Max Mystic weights (v1tm; read in place, nothing is written on sulphur's side: the
# leaf directory and its cache_dict.json are ours). Nothing is converted or built. A rerun changes nothing.
set -eo pipefail
G=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t933; R=/home/smarton/fasth3/data/t933; S=/home/smarton/fasth3/data/t828
M=/home/sulphur/tt_dit_cache/minimax-h3-v1/minimax-h3/comfy_pruned_v1tm_40222982784_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
HEAD_SHA=$(git -C $G rev-parse "${1:?commit}^{commit}"); T=$R/tree-${HEAD_SHA:0:12}
git -C $G/../t772 diff --quiet $HEAD_SHA -- ttnn tt_metal || { echo "the commit's ttnn/tt_metal differ from the built tree"; exit 3; }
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
echo "prep ok: $T at $(cat $T/COMMIT); Mystic leaf $(ls $L | wc -l) files"
