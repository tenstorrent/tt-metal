#!/bin/bash
# prep893.sh: what t893's blx04 jobs run on (CPU only, seconds; rerun after a driver edit).
#  tree       /home/smarton/fasth3/data/t893/tree: models, tests and pytest files of origin/ltx-rt at HEAD_SHA
#             (git archive), with the driver and fasth3_ab.py beside the H3 tests
#  binaries   worktrees/t764 (built; its ttnn and tt_metal equal HEAD_SHA's): no build
#  kernels    /home/smarton/fasth3/data/t893/jit: hard links of t864's cache (same binaries path)
#  weights    /home/smarton/fasth3/data/t893/dit_cache/minimax-h3: links to the converted entries #828 used
#             (10Eros-Max v1.0, text encoder, VAE, audio, and the image job's vision tower and VAE encoder)
#  key frames /home/smarton/fasth3/data/t828/keys/key_{first,last}.png (the standard sheet's image job), read in place
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t893; R=/home/smarton/fasth3/data/t893
B=$G/tt-project/worktrees/t764
HEAD_SHA=98bac7b10f3e57d1ab7bf98a7897f5a364b02bc9
git -C $B diff --quiet $HEAD_SHA -- ttnn tt_metal || { echo "[prep893] $B differs from $HEAD_SHA in ttnn or tt_metal"; exit 3; }
mkdir -p $R/tmp $R/out
if [ "$(cat $R/tree/COMMIT 2>/dev/null)" != $HEAD_SHA ]; then
  rm -rf $R/tree.new; mkdir -p $R/tree.new
  git -C $G archive $HEAD_SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $R/tree.new
  echo $HEAD_SHA > $R/tree.new/COMMIT
  [ ! -e $R/tree ] || mv $R/tree $R/tree.old.$$
  mv $R/tree.new $R/tree; rm -rf $R/tree.old.$$
fi
T=$R/tree/models/tt_dit/tests/models/minimax_h3
for f in test_t893_drive.py fasth3_ab.py; do cp $D/$f $T/.$f.new; mv $T/.$f.new $T/$f; done
[ -d $R/jit ] || cp -al /home/smarton/fasth3/data/t864/jit $R/jit
E=$R/dit_cache/minimax-h3; mkdir -p $E
S=/home/smarton/fasth3/data/t828/dit_cache/minimax-h3
for e in audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 comfy_pruned_v1t_40222982712_resident_adaln text_encoder \
  vae_decoder_t7_h16_w16_pxdenorm vision_tower vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44; do
  [ -d $S/$e ] || { echo "[prep893] missing $S/$e"; exit 3; }
  ln -sfn $S/$e $E/$e
done
for k in first last; do [ -r /home/smarton/fasth3/data/t828/keys/key_$k.png ] || { echo "[prep893] missing key_$k.png"; exit 3; }; done
echo "[prep893] tree $(cat $R/tree/COMMIT) binaries $B kernels $R/jit ($(ls $R/jit | wc -l) entries) weights: $(ls $E | wc -l) entries"
