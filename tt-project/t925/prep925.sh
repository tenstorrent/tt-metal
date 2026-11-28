#!/bin/bash
# prep925.sh: what t925's blx04 job runs on (CPU only, seconds; rerun after a driver edit).
#  tree       /home/smarton/fasth3/data/t925/tree: models, tests and pytest files of origin/ltx-rt at HEAD_SHA
#             (git archive), with the driver and fasth3_ab.py beside the H3 tests
#  binaries   worktrees/t764 (built; its ttnn and tt_metal equal HEAD_SHA's): no build
#  kernels    /home/smarton/fasth3/data/t925/jit: hard links of t875's cache (same binaries path)
#  weights    /home/smarton/fasth3/data/t925/dit_cache/minimax-h3: links to the converted entries #875 used
#             (10Eros-Max v1.0, text encoder, VAE, audio): no conversion
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t925; R=/home/smarton/fasth3/data/t925
B=$G/tt-project/worktrees/t764
HEAD_SHA=006e48b30d37628099290cab727142536ebf1302
git -C $B diff --quiet $HEAD_SHA -- ttnn tt_metal || { echo "[prep925] $B differs from $HEAD_SHA in ttnn or tt_metal"; exit 3; }
mkdir -p $R/tmp $R/out
if [ "$(cat $R/tree/COMMIT 2>/dev/null)" != $HEAD_SHA ]; then
  rm -rf $R/tree.new; mkdir -p $R/tree.new
  git -C $G archive $HEAD_SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $R/tree.new
  echo $HEAD_SHA > $R/tree.new/COMMIT
  [ ! -e $R/tree ] || mv $R/tree $R/tree.old.$$
  mv $R/tree.new $R/tree; rm -rf $R/tree.old.$$
fi
T=$R/tree/models/tt_dit/tests/models/minimax_h3
for f in test_t925_drive.py fasth3_ab.py; do cp $D/$f $T/.$f.new; mv $T/.$f.new $T/$f; done
# the two folders t875's jobs used with this build (its third one is from 11-13); minutes the first time
J=/home/smarton/fasth3/data/t875/jit
[ -e $R/jit/.linked ] || { mkdir -p $R/jit; cp -aln $J/tt-metal-cache $J/tt-metal-cache13535927564808533182 $R/jit/; touch $R/jit/.linked; }
E=$R/dit_cache/minimax-h3; mkdir -p $E
S=/home/smarton/fasth3/data/t828/dit_cache/minimax-h3
for e in audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 comfy_pruned_v1t_40222982712_resident_adaln text_encoder \
  vae_decoder_t7_h16_w16_pxdenorm; do
  [ -d $S/$e ] || { echo "[prep925] missing $S/$e"; exit 3; }
  ln -sfn $S/$e $E/$e
done
echo "[prep925] tree $(cat $R/tree/COMMIT) binaries $B kernels $R/jit ($(ls $R/jit | wc -l) entries) weights: $(ls $E | wc -l) entries"
