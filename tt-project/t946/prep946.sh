#!/bin/bash
# prep946.sh: what t946's blx04 job runs on (CPU only, seconds; rerun after a driver edit or a new head).
#  tree       /home/smarton/fasth3/data/t946/tree: models, tests and pytest files of the task branch's head
#             (git archive), with the clip driver and fasth3_ab.py beside the H3 tests
#  binaries   worktrees/t946, built by build946.sh at COMMIT.t946 (the head may differ from it in Python only);
#             the job's runtime root is that worktree, its kernel cache /home/smarton/fasth3/data/t946/jit
#  weights    dit_cache/minimax-h3: links to the converted entries #828 used (10Eros-Max v1.0, text encoder, VAE, audio)
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t946; R=/home/smarton/fasth3/data/t946
B=$G/tt-project/worktrees/t946
CODE=$(git -C $B rev-parse HEAD)
[ "$(cat $D/build946.done 2>/dev/null)" = 0 ] || { echo "[prep946] the build has not ended well (build946.done: $(cat $D/build946.done 2>/dev/null))"; exit 3; }
git -C $B diff --quiet $(cat $D/COMMIT.t946) $CODE -- ttnn tt_metal || { echo "[prep946] $CODE differs from the built $(cat $D/COMMIT.t946) in ttnn or tt_metal"; exit 3; }
git -C $B diff --quiet HEAD -- ttnn tt_metal models || { echo "[prep946] $B has uncommitted changes"; exit 3; }
mkdir -p $R/tmp $R/out
CF=ttnn/tt_lib/_internal/comparison_funcs.py
T=$R/tree
if [ "$(cat $T/COMMIT 2>/dev/null)" != $CODE ] || [ ! -e $T/$CF ]; then
  rm -rf $T.new; mkdir -p $T.new
  # $CF: tt_py_test_utils_common/comparison_funcs.py loads it by path from the tree's root
  git -C $B archive $CODE models tests tt_py_test_utils_common conftest.py pytest.ini $CF | tar -x -C $T.new
  echo $CODE > $T.new/COMMIT
  [ ! -e $T ] || mv $T $T.old.$$
  mv $T.new $T; rm -rf $T.old.$$
fi
put() { cp $D/$1 $2/.$1.new; mv $2/.$1.new $2/$1; }
put test_t946_drive.py $T/models/tt_dit/tests/models/minimax_h3; put fasth3_ab.py $T/models/tt_dit/tests/models/minimax_h3
E=$R/dit_cache/minimax-h3; mkdir -p $E
S=/home/smarton/fasth3/data/t828/dit_cache/minimax-h3
for e in audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 comfy_pruned_v1t_40222982712_resident_adaln text_encoder \
  vae_decoder_t7_h16_w16_pxdenorm; do
  [ -d $S/$e ] || { echo "[prep946] missing $S/$e"; exit 3; }
  ln -sfn $S/$e $E/$e
done
echo "[prep946] tree $(cat $T/COMMIT) built $(cat $D/COMMIT.t946) weights: $(ls $E | wc -l) entries"
