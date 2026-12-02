#!/bin/bash
# hybrid1123.sh <base>   (CPU only; base: s3m025 | v1n | v1nm025)
# <base> as a regular H3 folder for the tree's step-adapter pipeline. s3m025 is built by task #1140's hybrid1140.py
# (read only): base H3's time embedder and AdaLN projections (106 tensors), every other tensor from the file; the build
# checks the 51 AdaLN linears on all 1025 grid points and stops over its limit (2e-3). The ErosMax files fail that check
# (adaln1123.py: 3 to 5 % on all 51), so they are built by hybrid1123.py: the same, but the 51 AdaLN linears are the
# file's own, unfolded to full width with its adaln_basis and adaln_mean (limit 4e-3 against the file's table form).
# Then the base's own cache folder with links to the five shared leaves (the adapter leaf's name carries only the
# adapter, so each base needs its own folder). HYBRID1123_DRY=N (ErosMax files): the builder's check on N linears only.
#   s3m025   $R/weights/s3m025.safetensors (Sulphur 3 + Mystic V5 at 0.25, merge1123.py)
#   v1n      /home/sulphur/models/v1/v1n.safetensors (ErosMax, read only)
#   v1nm025  /home/sulphur/models/v1/v1nm025.safetensors (ErosMax + Mystic 0.25, read only)
# The build waits itself while the host has under 120 GB available (exit 75 after 4 h). exit 0: folder and links ready.
set -o pipefail
B=${1:?base}; R=/home/smarton/fasth3/data/t1123; P=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CONV=$R/tree-b6a097564b9a/models/tt_dit/models/transformers/minimax_h3/convert_comfy_minimax_h3.py
case $B in
s3m025) SRC=$R/weights/s3m025.safetensors; BUILDER=$P/t1140/hybrid1140.py ;;
v1n | v1nm025) SRC=/home/sulphur/models/v1/$B.safetensors; BUILDER=$P/t1123/hybrid1123.py ;;
*) echo "HYBRID1123 unknown base $B"; exit 2 ;;
esac
OUT=$R/h3-layout/$B
for f in $SRC $CONV $BUILDER /home/smarton/models/minimax-h3/transformer; do [ -e $f ] || { echo "HYBRID1123 missing $f"; exit 3; }; done
mkdir -p $R/h3-layout $R/tmp
if [ -n "${HYBRID1123_DRY:-}" ]; then
  cd $R/tmp && exec $P/harness/bin/fasth3-cpu $PY -I $BUILDER $SRC /home/smarton/models/minimax-h3 $OUT $CONV
fi
if [ -e $OUT/SOURCE.json ]; then
  echo "HYBRID1123 $B: folder already built"
else
  (cd $R/tmp && $P/harness/bin/fasth3-cpu $PY -I $BUILDER $SRC /home/smarton/models/minimax-h3 $OUT $CONV) || { rc=$?; echo "HYBRID1123 $B: build failed rc=$rc"; exit $rc; }
  [ -e $OUT/SOURCE.json ] || { echo "HYBRID1123 $B: no record after the build"; exit 4; }
fi
E=$R/dit_cache-$B/minimax-h3
for leaf in text_encoder vae_decoder_t7_h16_w16_pxdenorm audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 vision_tower \
  vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44; do
  mkdir -p $E/$leaf
  for l in $R/dit_cache/minimax-h3/$leaf/*; do
    [ -L "$l" ] && [ -e "$l" ] || { echo "HYBRID1123 $B: $l is no live link"; exit 5; }
    ln -sfn "$(readlink "$l")" $E/$leaf/$(basename "$l")
  done
done
echo "HYBRID1123 $B ok: $OUT, cache folder $E"
