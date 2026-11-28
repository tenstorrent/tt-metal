#!/bin/bash
# prep875.sh: what t875's blx04 jobs run on (CPU only, seconds; rerun after a driver edit).
#  tree       /home/smarton/fasth3/data/t875/tree: models, tests and pytest files of origin/ltx-rt at HEAD_SHA
#             (git archive), with the driver and fasth3_ab.py beside the H3 tests
#  binaries   worktrees/t764 (built; its ttnn and tt_metal equal HEAD_SHA's): no build
#  kernels    /home/smarton/fasth3/data/t875/jit: hard links of t864's cache (same binaries path)
#  weights    /home/smarton/fasth3/data/t875/dit_cache/minimax-h3: links to the converted entries #828 and #648
#             used (10Eros-Max v1.0, standard H3, HyperFlow, LightX2V, text encoder, VAE, audio): no conversion
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t875; R=/home/smarton/fasth3/data/t875
B=$G/tt-project/worktrees/t764
HEAD_SHA=98bac7b10f3e57d1ab7bf98a7897f5a364b02bc9
git -C $B diff --quiet $HEAD_SHA -- ttnn tt_metal || { echo "[prep875] $B differs from $HEAD_SHA in ttnn or tt_metal"; exit 3; }
mkdir -p $R/tmp $R/out
if [ "$(cat $R/tree/COMMIT 2>/dev/null)" != $HEAD_SHA ]; then
  rm -rf $R/tree.new; mkdir -p $R/tree.new
  git -C $G archive $HEAD_SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $R/tree.new
  echo $HEAD_SHA > $R/tree.new/COMMIT
  [ ! -e $R/tree ] || mv $R/tree $R/tree.old.$$
  mv $R/tree.new $R/tree; rm -rf $R/tree.old.$$
fi
T=$R/tree/models/tt_dit/tests/models/minimax_h3
for f in test_t875_drive.py fasth3_ab.py; do cp $D/$f $T/.$f.new; mv $T/.$f.new $T/$f; done
[ -d $R/jit ] || cp -al /home/smarton/fasth3/data/t864/jit $R/jit
E=$R/dit_cache/minimax-h3; mkdir -p $E
S=/home/smarton/fasth3/data/t828/dit_cache/minimax-h3
for e in audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 comfy_pruned_v1t_40222982712_resident_adaln text_encoder \
  transformer_resident_adaln transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0 \
  vae_decoder_t7_h16_w16_pxdenorm; do
  [ -d $S/$e ] || { echo "[prep875] missing $S/$e"; exit 3; }
  ln -sfn $S/$e $E/$e
done
L=transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0
[ -d /home/smarton/fasth3/data/t648/dit_cache/turbo/minimax-h3/$L ] || { echo "[prep875] missing the LightX2V entry"; exit 3; }
ln -sfn /home/smarton/fasth3/data/t648/dit_cache/turbo/minimax-h3/$L $E/$L
echo "[prep875] tree $(cat $R/tree/COMMIT) binaries $B kernels $R/jit ($(ls $R/jit | wc -l) entries) weights: $(ls $E | wc -l) entries"
