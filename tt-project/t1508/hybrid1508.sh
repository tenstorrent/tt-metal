#!/bin/bash
# hybrid1508.sh   (CPU only)
# The Mystic 0.25 fuse of ErosMax's 50-step file (/home/sulphur/models/v1/v1nm025.safetensors, read only) as a regular
# H3 folder for the tree's step-adapter pipeline, built for task #1508 the way task #1442 built v1n's
# (t1442/hybrid1442.sh, task #1123's hybrid1123.py, read only): the folders of tasks #1123 and #1197 are gone.
# This task's own places are under /home/smarton/fasth3/data/t1508: the folder and the cache folder (links to the
# shared leaves that task #1442's cache folder links; the first device job writes the LightX2V leaf there).
# The converter is the tree copy's of ltx-rt 74d30a3909cd in task #1442's data folder.
# HYBRID1123_DRY=N: the builder's check on N linears only. exit 0: folder and links ready.
set -o pipefail
B=v1nm025; S=/home/smarton/fasth3/data/t1442; T=/home/smarton/fasth3/data/t1508; P=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CONV=$S/tree-74d30a3909cd/models/tt_dit/models/transformers/minimax_h3/convert_comfy_minimax_h3.py
SRC=/home/sulphur/models/v1/$B.safetensors; BUILDER=$P/t1123/hybrid1123.py
OUT=$T/h3-layout/$B
for f in $SRC $CONV $BUILDER /home/smarton/models/minimax-h3/transformer; do [ -e $f ] || { echo "HYBRID1508 missing $f"; exit 3; }; done
mkdir -p $T/h3-layout $T/tmp
if [ -n "${HYBRID1123_DRY:-}" ]; then
  cd $T/tmp && exec $P/harness/bin/fasth3-cpu $PY -I $BUILDER $SRC /home/smarton/models/minimax-h3 $OUT $CONV
fi
if [ -e $OUT/SOURCE.json ]; then
  echo "HYBRID1508 $B: folder already built"
else
  (cd $T/tmp && $P/harness/bin/fasth3-cpu $PY -I $BUILDER $SRC /home/smarton/models/minimax-h3 $OUT $CONV) || { rc=$?; echo "HYBRID1508 $B: build failed rc=$rc"; exit $rc; }
  [ -e $OUT/SOURCE.json ] || { echo "HYBRID1508 $B: no record after the build"; exit 4; }
fi
E=$T/dit_cache-$B/minimax-h3
for leaf in text_encoder vae_decoder_t7_h16_w16_pxdenorm audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 vision_tower \
  vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44 vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc; do
  mkdir -p $E/$leaf
  for l in $S/dit_cache-v1n/minimax-h3/$leaf/*; do
    [ -e "$l" ] || { echo "HYBRID1508 $B: $l does not resolve"; exit 5; }
    if [ -L "$l" ]; then ln -sfn "$(readlink "$l")" $E/$leaf/$(basename "$l")
    elif [ ! -e $E/$leaf/$(basename "$l") ]; then cp -a --reflink=auto "$l" $E/$leaf/$(basename "$l").new && mv $E/$leaf/$(basename "$l").new $E/$leaf/$(basename "$l")  # a real file in task 1442's folder: our reflink copy
    fi
  done
done
echo "HYBRID1508 $B ok: $OUT, cache folder $E"
