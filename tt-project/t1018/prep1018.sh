#!/bin/bash
# t1018: the data folder of its blx04 job, /home/smarton/fasth3/data/t1018 (t1006's prep1006.sh, as its job 276 was
# staged). A tree snapshot of one commit (prep1018.sh <commit>, kept as tree-<sha12>), a copy-on-write copy of t1006's
# kernel cache (same binaries path, worktrees/t889, same model file and clip shapes) and links to the converted weights
# #828's jobs wrote (the v1t leaf among them). Nothing is converted or built. A rerun changes nothing.
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t1018
S=/home/smarton/fasth3/data/t828; B=$P/worktrees/t889
HEAD_SHA=$(git -C $G rev-parse "${1:?commit}^{commit}"); T=$R/tree-${HEAD_SHA:0:12}
git -C $B diff --quiet $HEAD_SHA -- ttnn tt_metal || { echo "the commit's ttnn/tt_metal differ from the built tree"; exit 3; }
mkdir -p $R/tmp $R/out $R/dit_cache/minimax-h3
if [ "$(cat $T/COMMIT 2>/dev/null)" != $HEAD_SHA ]; then
  rm -rf $T.new; mkdir $T.new
  git -C $G archive $HEAD_SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $HEAD_SHA > $T.new/COMMIT
  mv $T.new $T
fi
if [ ! -d $R/jit ]; then
  rm -rf $R/jit.new
  nice -n 19 cp -a --reflink=always /home/smarton/fasth3/data/t1006/jit $R/jit.new
  mv $R/jit.new $R/jit
fi
E=$R/dit_cache/minimax-h3
for e in text_encoder vae_decoder_t7_h16_w16_pxdenorm audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 \
  comfy_pruned_v1t_40222982712_resident_adaln; do
  [ -e $E/$e ] || ln -s "$(readlink -f $S/dit_cache/minimax-h3/$e)" $E/$e
done
echo "prep ok: $T at $(cat $T/COMMIT); kernels $R/jit ($(ls $R/jit | wc -l) entries); weights $(ls $E | wc -l) entries"
