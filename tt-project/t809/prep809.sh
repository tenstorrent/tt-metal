#!/bin/bash
# t809: the job's tree snapshot of the landing head, the driver beside the H3 tests, the kernel cache and the
# weight caches. No device. Rerun after any change to the driver.
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t809; R=/home/smarton/fasth3/data/t809
B=$G/tt-project/worktrees/t764
HEAD_SHA=e3cdf8f2589caae6483336efd29787887c24ed5a
git -C $B diff --quiet $HEAD_SHA -- ttnn tt_metal || { echo "[t809] built tree $B differs from $HEAD_SHA in ttnn or tt_metal"; exit 3; }
mkdir -p $R/tmp $R/out
if [ "$(cat $R/tree/COMMIT 2>/dev/null)" != $HEAD_SHA ]; then
  rm -rf $R/tree.new; mkdir -p $R/tree.new
  git -C $G archive $HEAD_SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $R/tree.new
  echo $HEAD_SHA > $R/tree.new/COMMIT
  [ ! -e $R/tree ] || mv $R/tree $R/tree.old.$$
  mv $R/tree.new $R/tree; rm -rf $R/tree.old.$$
fi
T=$R/tree/models/tt_dit/tests/models/minimax_h3
for f in test_t809_drive.py fasth3_ab.py; do cp $D/$f $T/.$f.new; mv $T/.$f.new $T/$f; done
# Hard links of t893's kernel cache; a copy that was cut short resumes.
if [ ! -d $R/jit ]; then
  mkdir -p $R/jit.new
  cp -aln /home/smarton/fasth3/data/t893/jit/. $R/jit.new/
  mv $R/jit.new $R/jit
fi
# The default layout's weight caches are the shared ones (read only); the row-parallel one is written here.
E=$R/dit_cache/minimax-h3; mkdir -p $E
S=/home/smarton/fasth3/data/t828/dit_cache/minimax-h3
for e in audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 comfy_pruned_v1t_40222982712_resident_adaln text_encoder \
  vae_decoder_t7_h16_w16_pxdenorm; do
  [ -d $S/$e ] || { echo "[t809] missing $S/$e"; exit 3; }
  ln -sfn $S/$e $E/$e
done
echo "[t809] prep done: $R/tree at $HEAD_SHA"
