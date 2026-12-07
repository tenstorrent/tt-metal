#!/bin/bash
# hybrid1442.sh   (CPU only)
# ErosMax's 50-step file (/home/sulphur/models/v1/v1n.safetensors, read only) as a regular H3 folder for the tree's
# step-adapter pipeline, built again for task #1442 by task #1123's hybrid1123.py (read only; the recipe of the 12-02
# rows v1nlx and v1nhf): task #1123's folder and its device weight leaves were removed on 12-03. A copy of
# t1261/hybrid1261.sh with this task's own places: the folder and the cache folder (links to the shared leaves that
# task #1422's cache folder links; the first device job of each adapter writes its leaf there) are under
# /home/smarton/fasth3/data/t1442. The converter is the tree copy's of ltx-rt 74d30a3909cd (sha256 f6bb8cc2cb08, the
# same file as in task #1123's tree copy of b6a097564b9a).
# HYBRID1123_DRY=N: the builder's check on N linears only. exit 0: folder and links ready.
set -o pipefail
B=v1n; S=/home/smarton/fasth3/data/t1422; T=/home/smarton/fasth3/data/t1442; P=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CONV=$T/tree-74d30a3909cd/models/tt_dit/models/transformers/minimax_h3/convert_comfy_minimax_h3.py
SRC=/home/sulphur/models/v1/$B.safetensors; BUILDER=$P/t1123/hybrid1123.py
OUT=$T/h3-layout/$B
for f in $SRC $CONV $BUILDER /home/smarton/models/minimax-h3/transformer; do [ -e $f ] || { echo "HYBRID1442 missing $f"; exit 3; }; done
mkdir -p $T/h3-layout $T/tmp
if [ -n "${HYBRID1123_DRY:-}" ]; then
  cd $T/tmp && exec $P/harness/bin/fasth3-cpu $PY -I $BUILDER $SRC /home/smarton/models/minimax-h3 $OUT $CONV
fi
if [ -e $OUT/SOURCE.json ]; then
  echo "HYBRID1442 $B: folder already built"
else
  (cd $T/tmp && $P/harness/bin/fasth3-cpu $PY -I $BUILDER $SRC /home/smarton/models/minimax-h3 $OUT $CONV) || { rc=$?; echo "HYBRID1442 $B: build failed rc=$rc"; exit $rc; }
  [ -e $OUT/SOURCE.json ] || { echo "HYBRID1442 $B: no record after the build"; exit 4; }
fi
E=$T/dit_cache-$B/minimax-h3
for leaf in text_encoder vae_decoder_t7_h16_w16_pxdenorm audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 vision_tower \
  vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44 vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc; do
  mkdir -p $E/$leaf
  for l in $S/dit_cache/minimax-h3/$leaf/*; do
    [ -e "$l" ] || { echo "HYBRID1442 $B: $l does not resolve"; exit 5; }
    if [ -L "$l" ]; then ln -sfn "$(readlink "$l")" $E/$leaf/$(basename "$l")
    elif [ ! -e $E/$leaf/$(basename "$l") ]; then cp -a --reflink=auto "$l" $E/$leaf/$(basename "$l").new && mv $E/$leaf/$(basename "$l").new $E/$leaf/$(basename "$l")  # task 1422's own leaf: our copy
    fi
  done
done
echo "HYBRID1442 $B ok: $OUT, cache folder $E"
