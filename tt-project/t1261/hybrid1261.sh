#!/bin/bash
# hybrid1261.sh   (CPU only)
# ErosMax full + Mystic 0.25 (/home/sulphur/models/v1/v1nm025.safetensors, read only) as a regular H3 folder for the
# tree's step-adapter pipeline, built again for task #1261 by task #1123's hybrid1123.py (read only): task #1197
# removed the folder and its device weight leaf at 10:34 PST 12-03. A copy of t1123/hybrid1123.sh with this task's
# own places: the folder and the cache folder (links to task #1123's five shared leaves; the first device job writes
# the adapter leaf there) are under /home/smarton/fasth3/data/t1261, so their removal touches nothing of task #1123.
# HYBRID1123_DRY=N: the builder's check on N linears only. exit 0: folder and links ready.
set -o pipefail
B=v1nm025; R=/home/smarton/fasth3/data/t1123; T=/home/smarton/fasth3/data/t1261; P=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CONV=$R/tree-b6a097564b9a/models/tt_dit/models/transformers/minimax_h3/convert_comfy_minimax_h3.py
SRC=/home/sulphur/models/v1/$B.safetensors; BUILDER=$P/t1123/hybrid1123.py
OUT=$T/h3-layout/$B
for f in $SRC $CONV $BUILDER /home/smarton/models/minimax-h3/transformer; do [ -e $f ] || { echo "HYBRID1261 missing $f"; exit 3; }; done
mkdir -p $T/h3-layout $T/tmp
if [ -n "${HYBRID1123_DRY:-}" ]; then
  cd $T/tmp && exec $P/harness/bin/fasth3-cpu $PY -I $BUILDER $SRC /home/smarton/models/minimax-h3 $OUT $CONV
fi
if [ -e $OUT/SOURCE.json ]; then
  echo "HYBRID1261 $B: folder already built"
else
  (cd $T/tmp && $P/harness/bin/fasth3-cpu $PY -I $BUILDER $SRC /home/smarton/models/minimax-h3 $OUT $CONV) || { rc=$?; echo "HYBRID1261 $B: build failed rc=$rc"; exit $rc; }
  [ -e $OUT/SOURCE.json ] || { echo "HYBRID1261 $B: no record after the build"; exit 4; }
fi
E=$T/dit_cache-$B/minimax-h3
for leaf in text_encoder vae_decoder_t7_h16_w16_pxdenorm audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 vision_tower \
  vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44; do
  mkdir -p $E/$leaf
  for l in $R/dit_cache/minimax-h3/$leaf/*; do
    [ -L "$l" ] && [ -e "$l" ] || { echo "HYBRID1261 $B: $l is no live link"; exit 5; }
    ln -sfn "$(readlink "$l")" $E/$leaf/$(basename "$l")
  done
done
echo "HYBRID1261 $B ok: $OUT, cache folder $E"
