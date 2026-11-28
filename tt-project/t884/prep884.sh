#!/bin/bash
# prep884.sh: what t884's blx04 jobs run on (CPU only, seconds; rerun after a driver edit).
#  tree       /home/smarton/fasth3/data/t884/tree: models, tests and pytest files of the task head HEAD_SHA
#             (git archive), with the driver and fasth3_ab.py beside the H3 tests
#  binaries   worktrees/t764 (built; its ttnn and tt_metal equal HEAD_SHA's): no build
#  kernels    /home/smarton/fasth3/data/t884/jit: hard links of t875's cache (same binaries path)
#  weights    /home/smarton/fasth3/data/t884/dit_cache/minimax-h3: links to converted entries (#772's 10Eros-Max
#             beta7_fix1; #828's HyperFlow, text encoder, VAE, audio, which #875 runs on): no conversion
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t884; R=/home/smarton/fasth3/data/t884
B=$G/tt-project/worktrees/t764
HEAD_SHA=986a8c969212fb32888b43e56e5c0314bf09cdcd
git -C $B diff --quiet $HEAD_SHA -- ttnn tt_metal || { echo "[prep884] $B differs from $HEAD_SHA in ttnn or tt_metal"; exit 3; }
mkdir -p $R/tmp $R/out
if [ "$(cat $R/tree/COMMIT 2>/dev/null)" != $HEAD_SHA ]; then
  rm -rf $R/tree.new; mkdir -p $R/tree.new
  git -C $G archive $HEAD_SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $R/tree.new
  echo $HEAD_SHA > $R/tree.new/COMMIT
  [ ! -e $R/tree ] || mv $R/tree $R/tree.old.$$
  mv $R/tree.new $R/tree; rm -rf $R/tree.old.$$
fi
T=$R/tree/models/tt_dit/tests/models/minimax_h3
for f in test_t884_drive.py fasth3_ab.py; do cp $D/$f $T/.$f.new; mv $T/.$f.new $T/$f; done
[ -d $R/jit ] || cp -al /home/smarton/fasth3/data/t875/jit $R/jit
E=$R/dit_cache/minimax-h3; mkdir -p $E
S=/home/smarton/fasth3/data/t828/dit_cache/minimax-h3
for e in audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 text_encoder transformer_resident_adaln \
  transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0 vae_decoder_t7_h16_w16_pxdenorm; do
  [ -d $S/$e ] || { echo "[prep884] missing $S/$e"; exit 3; }
  ln -sfn $S/$e $E/$e
done
L=comfy_pruned_10Eros_Max_h3_8stepTURBO_beta7_fix1_40265608072_resident_adaln
[ -d /home/smarton/fasth3/data/t772/dit_cache/all/minimax-h3/$L ] || { echo "[prep884] missing the 10Eros-Max beta7_fix1 entry"; exit 3; }
ln -sfn /home/smarton/fasth3/data/t772/dit_cache/all/minimax-h3/$L $E/$L
echo "[prep884] tree $(cat $R/tree/COMMIT) binaries $B kernels $R/jit ($(ls $R/jit | wc -l) entries) weights: $(ls $E | wc -l) entries"
