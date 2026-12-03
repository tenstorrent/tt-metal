#!/bin/bash
# prep1194.sh: what task #1194's two device twins need on blx04, CPU only (no device, no broker job). Run once
# before the first submit; a rerun skips what is there. Task 1188's prep1188.sh, for base H3 with the two adapters.
#   - a tree copy of ltx-rt's tip (COMMIT.run) under /home/smarton/fasth3/data/t1194
#   - our own weight-cache folder holding links to leaves other owners keep (read only) and one copy (the float32
#     start-frame encoder leaf, 237 M: its load may write a lock file). The sources are the leaves task 1136's
#     cache folder points at (base H3 only: no comfy_pruned leaf is linked).
#   - a copy of the tip's kernel cache (task 1187's, about 4.7 G)
#   - the case file and start frame of task 1160, checked against the CPU run's own inputs
set -euo pipefail
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project; D=$P/t1194; Q=/home/smarton/fasth3/data; R=$Q/t1194
BW=$P/worktrees/t1140-land; SHA=$(head -1 $D/COMMIT.run); T=$R/tree-${SHA:0:12}
git -C $BW diff --quiet "$(cat $P/t1140/COMMIT.build)" $SHA -- ttnn tt_metal || { echo "PREP1194 the build's ttnn and tt_metal sources differ from $SHA"; exit 3; }
mkdir -p $R/tmp $R/out $R/frames
if [ ! -s $T/COMMIT ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $BW > $T.new/BUILD.wt; echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
E=$R/dit_cache/minimax-h3; O=$Q/t1136/dit_cache/minimax-h3
link() {  # link <folder> <leaf>: our own folder holding one link to the leaf task 1136's folder resolves to
  local src; src=$(readlink -f $O/$1/$2)
  [ -e "$src/cache_dict.json" ] || { echo "PREP1194 missing leaf $O/$1/$2 ($src)"; exit 3; }
  mkdir -p $E/$1; [ -e $E/$1/$2 ] || ln -s $src $E/$1/$2
}
link text_encoder TP4_0_SP8_1_mesh4x8_bf16_FSDP
link audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 TP1_0_mesh4x8_fp32
link vision_tower TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1
link vae_decoder_t7_h16_w16_pxdenorm TP1_0_mesh4x8_fp32_c42e2d98bd5de
link transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0 TP4_0_SP8_1_mesh4x8_bf16
link transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0 TP4_0_SP8_1_mesh4x8_bf16
V=vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc; L=TP1_0_mesh4x8_fp32_cc8aae6680162
if [ ! -d $E/$V/$L ]; then
  src=$(readlink -f $O/$V/$L)
  [ -e "$src/cache_dict.json" ] || { echo "PREP1194 missing leaf $O/$V/$L"; exit 3; }
  mkdir -p $E/$V; rm -rf $E/$V/$L.new
  nice -n 19 cp -a --reflink=auto $src $E/$V/$L.new
  find $E/$V/$L.new -name '*.lock' -delete
  [ "$(find $src -type f ! -name '*.lock' | wc -l)" = "$(find $E/$V/$L.new -type f | wc -l)" ] || { echo "PREP1194 the copy of $V is short"; exit 3; }
  mv $E/$V/$L.new $E/$V/$L
fi
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1194 broken link under $R/dit_cache"; exit 3; }
if [ ! -d $R/jit-tip ]; then
  J=$Q/t1187/jit-tip; [ -d $J ] || J=$Q/t1140/jit-tip
  rm -rf $R/jit-tip.new; nice -n 19 cp -a --reflink=auto $J $R/jit-tip.new; mv $R/jit-tip.new $R/jit-tip
fi
[ -s $R/cases.json ] || cp $Q/t1160/cases.json $R/cases.json
[ -s $R/frames/ex4-first.png ] || cp $Q/t1160/frames/ex4-first.png $R/frames/ex4-first.png
cmp -s $R/frames/ex4-first.png $Q/t1185/inputs/ex4-first.png || { echo "PREP1194 the start frame is not the CPU run's"; exit 3; }
/usr/bin/python3 -I - $R/cases.json $Q/t1185/inputs/ex4-prompt.txt <<'PY'
import json, sys
case = json.load(open(sys.argv[1]))["ex4"]["video_prompt"]
ref = open(sys.argv[2]).read()
assert case == ref or case.strip() == ref.strip(), "the device case's prompt is not the CPU run's"
print("PREP1194 prompt: %d chars, %s the CPU run's" % (len(case), "equal to" if case == ref else "equal after strip to"))
PY
echo "PREP1194 ok: tree $T, cache $E ($(find $E -maxdepth 2 -mindepth 2 | wc -l) leaves), kernels $(find $R/jit-tip -type f | wc -l) files"
