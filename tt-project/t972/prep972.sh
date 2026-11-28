#!/usr/bin/env bash
# t972 prep (CPU only, no device): the tree snapshot of the code under test, the converted weights and our kernel
# cache under /home/smarton/fasth3/data/t972. A rerun refreshes the driver copy and keeps the rest.
#   prep972.sh
# Code: ltx-rt f978620f6b3, on the binaries of tt-project/worktrees/t941 (built at tt-project/t941/COMMIT.t941, no
# difference in ttnn/ or tt_metal/). Converted weights of the ref2v adapter: a reflink copy of sulphur's entry (its
# name is the one this code computes: adapter sha256 e470d3043fb3, strength 1.0), never a link into sulphur's tree.
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project; D=$P/t972; R=/home/smarton/fasth3/data/t972; B=$P/worktrees/t941
CODE=f978620f6b359e68ca6f3559b8257ab3c987a595; BUILD=$(cat $P/t941/COMMIT.t941); T=$R/tree
LORA=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors
X=transformer_ref_resident_adaln_minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16_e470d3043fb3_x1.0
SX=/home/smarton/sulphur/t7048/root/tt_dit_cache/minimax-h3/minimax-h3/$X
S=/home/smarton/fasth3/data/t772/dit_cache/all/minimax-h3; E=$R/dit_cache/minimax-h3
[ "$(cat $P/t941/build941.done 2>/dev/null)" = 0 ] || { echo "no finished build in $B"; exit 3; }
git -C $B diff --quiet $BUILD $CODE -- ttnn tt_metal || { echo "build $BUILD differs from $CODE in ttnn/ or tt_metal/"; exit 3; }
[ "$(sha256sum $LORA | cut -c1-12)" = e470d3043fb3 ] || { echo "adapter file is not the one sulphur converted"; exit 3; }
mkdir -p $R/tmp $R/out $E
if [ "$(cat $T/COMMIT 2>/dev/null)" != $CODE ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $B archive $CODE models tests tt_py_test_utils_common conftest.py pytest.ini ttnn/tt_lib/_internal/comparison_funcs.py | tar -x -C $T.new
  echo $CODE > $T.new/COMMIT
  rm -rf $T.old; [ -d $T ] && mv $T $T.old; mv $T.new $T; rm -rf $T.old
fi
put() { cp $D/$1 $2/.$1.new; mv $2/.$1.new $2/$1; }
put test_t972_drive.py $T/models/tt_dit/tests/models/minimax_h3
put fasth3_ab.py $T/models/tt_dit/tests/models/minimax_h3
for e in audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 text_encoder vae_decoder_t7_h16_w16_pxdenorm \
    vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44 vision_tower; do
  [ -e $S/$e ] || { echo "no converted $e in $S"; exit 3; }
  ln -sfn $S/$e $E/$e
done
if [ ! -d $E/$X ]; then
  rm -rf $E/$X.new; nice -n 19 cp -a --reflink=always $SX $E/$X.new; mv $E/$X.new $E/$X
fi
# Kernel cache: the shared /home/smarton/fasth3/data/t772/jit (t960's ref2va kernels were merged into it by hand,
# `cp -a -n --reflink=always`: a copy of our own counts 50 G against the data folder's 800 G limit).
J=/home/smarton/fasth3/data/t772/jit; [ -d $J/tt-metal-cache13535927564808533182/kernels ] || { echo "no kernel cache $J" >&2; exit 3; }
echo "prep ok: $T at $(cat $T/COMMIT); adapter leaf $(ls $E/$X/TP4_0_SP8_1_mesh4x8_bf16 | wc -l) files; kernel cache $J"
