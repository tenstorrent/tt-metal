#!/bin/bash
# prep900.sh: what t900's blx04 jobs run on (CPU only, seconds; rerun after a driver edit).
#  tree       /home/smarton/fasth3/data/t900/tree: models, tests and pytest files of the task branch at CODE
#             (git archive), with the clip driver and fasth3_ab.py beside the H3 tests and the replay driver beside
#             the op's tests; tree_head: CODE merged with ltx-rt as it moved during the task (HEADC, Python only:
#             the binaries are the same), for run900.sh h243; tree_ltx: the same of origin/ltx-rt (LTX), for the replay's ltx arm
#  binaries   worktrees/t900 (built at COMMIT.t900; its ttnn and tt_metal differ from BASE only in C1's kernel
#             header) and worktrees/t764 (origin/ltx-rt's ttnn and tt_metal, built): no build here
#  kernels    one runtime root per kernel arm under snap/ (mkroot900.py: links to the built tree, the op's kernel
#             folder replaced), each with its own cold kernel cache jit_<arm>:
#               base  built t900 + kernels of BASE (ltx-rt with #871's two commits)
#               c1    built t900 + kernels of C1 (BASE with #904's member-table cut)
#               ltx   built t764 + kernels of origin/ltx-rt (what #874's model was fitted on)
#  weights    dit_cache/minimax-h3: links to the converted entries #828 used (10Eros-Max v1.0, text encoder, VAE,
#             audio, and the image job's vision tower and VAE encoder)
#  key frames /home/smarton/fasth3/data/t828/keys/key_{first,last}.png (the standard sheet's image job), read in place
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t900; R=/home/smarton/fasth3/data/t900
B=$G/tt-project/worktrees/t900; BL=$G/tt-project/worktrees/t764
KS=ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels
CODE=b662fa9ea97e268444142c6a0e96a65e4d05694c
BASE=f1316c9626c47cd0df58bfa6e3e6e67a017f73bc
C1=7c3a74883b1d4df270eaa42babae57e698da6376
LTX=d7b4928b5cae2cc9817e0cb2b1a2a41847d027fc
HEADC=34080d83c2ff93e0583346a1608af9244f62073e
[ "$(cat $D/COMMIT.t900)" = $CODE ] || { echo "[prep900] $B was built at $(cat $D/COMMIT.t900), not $CODE"; exit 3; }
git -C $B diff --quiet $CODE -- ttnn tt_metal || { echo "[prep900] $B differs from $CODE in ttnn or tt_metal"; exit 3; }
[ -z "$(git -C $B diff --name-only $BASE $CODE -- ttnn tt_metal | grep -v "^$KS/")" ] || { echo "[prep900] $CODE differs from $BASE outside $KS"; exit 3; }
[ -z "$(git -C $G diff --name-only $CODE $HEADC -- ttnn tt_metal)" ] || { echo "[prep900] $HEADC differs from $CODE in ttnn or tt_metal"; exit 3; }
git -C $BL diff --quiet $LTX -- ttnn tt_metal || { echo "[prep900] $BL differs from $LTX in ttnn or tt_metal"; exit 3; }
mkdir -p $R/tmp $R/out $R/snap $R/k
CF=ttnn/tt_lib/_internal/comparison_funcs.py
snap_tree() {  # <folder> <sha>
  # $CF: tt_py_test_utils_common/comparison_funcs.py loads it by path from the tree's root
  [ "$(cat $1/COMMIT 2>/dev/null)" != $2 ] || [ ! -e $1/$CF ] || return 0
  rm -rf $1.new; mkdir -p $1.new
  git -C $G archive $2 models tests tt_py_test_utils_common conftest.py pytest.ini $CF | tar -x -C $1.new
  echo $2 > $1.new/COMMIT
  [ ! -e $1 ] || mv $1 $1.old.$$
  mv $1.new $1; rm -rf $1.old.$$
}
snap_tree $R/tree $CODE
snap_tree $R/tree_ltx $LTX
snap_tree $R/tree_head $HEADC
put() { cp $D/$1 $2/.$1.new; mv $2/.$1.new $2/$1; }
T=$R/tree/models/tt_dit/tests/models/minimax_h3
put test_t900_drive.py $T; put fasth3_ab.py $T
T=$R/tree_head/models/tt_dit/tests/models/minimax_h3
put test_t900_drive.py $T; put fasth3_ab.py $T
put test_t900_replay.py $R/tree/tests/nightly/blackhole/sdpa
put test_t900_replay.py $R/tree_ltx/tests/nightly/blackhole/sdpa
root() {  # <arm> <built tree> <kernel sha>
  [ "$(cat $R/snap/$1/KERNELS 2>/dev/null)" != $3 ] || return 0
  rm -rf $R/k/$1 $R/snap/$1; mkdir -p $R/k/$1
  git -C $G archive $3 $KS | tar -x -C $R/k/$1
  python3 $D/mkroot900.py $2 $R/snap/$1 $KS=$R/k/$1/$KS
  echo $3 > $R/snap/$1/KERNELS
}
root base $B $BASE
root c1 $B $C1
root ltx $BL $LTX
E=$R/dit_cache/minimax-h3; mkdir -p $E
S=/home/smarton/fasth3/data/t828/dit_cache/minimax-h3
for e in audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 comfy_pruned_v1t_40222982712_resident_adaln text_encoder \
  vae_decoder_t7_h16_w16_pxdenorm vision_tower vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44; do
  [ -d $S/$e ] || { echo "[prep900] missing $S/$e"; exit 3; }
  ln -sfn $S/$e $E/$e
done
for k in first last; do [ -r /home/smarton/fasth3/data/t828/keys/key_$k.png ] || { echo "[prep900] missing key_$k.png"; exit 3; }; done
echo "[prep900] tree $(cat $R/tree/COMMIT) tree_ltx $(cat $R/tree_ltx/COMMIT) roots: $(for a in base c1 ltx; do printf '%s=%s ' $a $(cut -c1-11 $R/snap/$a/KERNELS); done) weights: $(ls $E | wc -l) entries"
