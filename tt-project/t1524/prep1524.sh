#!/bin/bash
# prep1524.sh: CPU staging for task 1524's device jobs (no device, no build, nothing submitted).
# Run: tt-project/harness/bin/fasth3-cpu bash tt-project/t1524/prep1524.sh
#  - source tree: git archive of origin/ltx-rt's head $SHA into $R/tree-<sha12> (the root's HEAD is not moved)
#  - weight leaves: reflink copies (same btrfs, no space used; links followed) into $R/dit_cache/minimax-h3:
#      shared leaves (text encoder, VAE, vision tower, audio decoder) from task 1519's cache,
#      j1 LightX2V fl2v v1.3 from task 1124's, j2 LightX2V ref2v v1.0 from task 1275's,
#      j3 HyperFlow on transformer_ref (sharded, MINIMAX_H3_DIT_FSDP=1) from serving's cache (read only there)
#  - kernel cache: reflink copy of task 1519's jit (the same build, worktrees/t1140-land)
# Safe to run again: what is staged already is left alone.
set -euo pipefail
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t1524
SHA=bb3645e89ac9773ff63a0e497a75f1374f98d0e2; T=$R/tree-${SHA:0:12}
C=$R/dit_cache/minimax-h3; LEAF=TP4_0_SP8_1_mesh4x8_bf16
S19=/home/smarton/fasth3/data/t1519; SERVED=/home/sulphur/tt_dit_cache/minimax-h3/minimax-h3
FL=transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0
RF=transformer_ref_resident_adaln_minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16_e470d3043fb3_x1.0
HF=transformer_ref_resident_adaln_fsdp_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0
mkdir -p "$C" "$R/tmp"

head=$(git -C $G rev-parse origin/ltx-rt)
[ "$head" = $SHA ] || echo "PREP1524 note: origin/ltx-rt is now $head; the jobs stay on $SHA"
if [ ! -e "$T/COMMIT" ]; then
  rm -rf "$T.new"; mkdir -p "$T.new"
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C "$T.new"
  echo $SHA > "$T.new/COMMIT"
  mv "$T.new" "$T"
fi
[ "$(cat "$T/COMMIT")" = $SHA ] || { echo "PREP1524 $T is not $SHA"; exit 3; }

leaf() {  # leaf <source folder> <name>: a reflink copy of one cache folder, links followed (the earlier tasks' caches
  # are links into serving's cache, which a cron prunes); never a byte copy, never a link in ours
  [ -e "$C/$2" ] && return 0
  [ -d "$1/$2" ] || { echo "PREP1524 missing source $1/$2"; exit 3; }
  [ -z "$(find "$1/$2" -maxdepth 3 -xtype l -print -quit)" ] || { echo "PREP1524 $1/$2 holds a broken link"; exit 3; }
  rm -rf "$C/$2.part"
  cp -rL --reflink=always --preserve=timestamps "$1/$2" "$C/$2.part"
  mv "$C/$2.part" "$C/$2"
  echo "PREP1524 staged $2 from $1"
}
for d in text_encoder vae_decoder_t7_h16_w16_pxdenorm audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 vision_tower \
         vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44; do
  leaf $S19/dit_cache/minimax-h3 $d
done
leaf /home/smarton/fasth3/data/t1124/dit_cache/minimax-h3 $FL
leaf /home/smarton/fasth3/data/t1275/dit_cache/minimax-h3 $RF
leaf $SERVED $HF
find "$R/dit_cache" -name '*.lock' -delete
if [ ! -e "$R/jit" ]; then
  rm -rf "$R/jit.part"
  cp -r --reflink=always --preserve=timestamps $S19/jit "$R/jit.part"
  mv "$R/jit.part" "$R/jit"
fi

bad=$(find "$R/dit_cache" -maxdepth 4 -type l -print -quit)
[ -z "$bad" ] || { echo "PREP1524 a link is left in our cache: $bad"; exit 3; }
for t in $FL $RF $HF; do
  [ -e "$C/$t/$LEAF/cache_dict.json" ] || { echo "PREP1524 $t/$LEAF has no cache_dict.json"; exit 3; }
  echo "PREP1524 $t: $(find "$C/$t/$LEAF" -type f | wc -l) files"
done
echo "PREP1524 ok: tree $T, cache $C, jit $R/jit"
