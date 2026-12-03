#!/bin/bash
# prep1267.sh: what task #1267's device twin needs on blx04, CPU only (no device, no broker job). Run once before
# the submit; a rerun skips what is there. Task 1194's prep1194.sh for the first+last-frame LightX2V job.
#   - a tree copy of ltx-rt's tip (COMMIT.run) under /home/smarton/fasth3/data/t1267
#   - our own weight-cache folder holding links to the leaves task 1194's folder resolves to (other owners keep
#     them, read only) and one copy (the float32 keyframe encoder leaf: its load may write a lock file). Base H3
#     with the LightX2V adapter only: no HyperFlow and no finetune leaf is linked.
#   - a copy of the tip's kernel cache: task 1230's with task 1194's laid over it (same build, same tree paths)
#   - the case file of task 1194, checked against the CPU run's own prompt file
set -euo pipefail
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project; D=$P/t1267; Q=/home/smarton/fasth3/data; R=$Q/t1267
BW=$P/worktrees/t1140-land; SHA=$(head -1 $D/COMMIT.run); T=$R/tree-${SHA:0:12}
git -C $BW diff --quiet "$(cat $P/t1140/COMMIT.build)" $SHA -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' \
  || { echo "PREP1267 the build's ttnn and tt_metal sources differ from $SHA"; exit 3; }
git -C $BW diff --quiet $SHA -- ttnn tt_metal || { echo "PREP1267 the build worktree's sources differ from $SHA"; exit 3; }
mkdir -p $R/tmp $R/out
if [ ! -s $T/COMMIT ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $BW > $T.new/BUILD.wt; echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
E=$R/dit_cache/minimax-h3; O=$Q/t1194/dit_cache/minimax-h3
link() {  # link <folder> <leaf>: our own folder holding one link to the leaf task 1194's folder resolves to
  local src; src=$(readlink -f $O/$1/$2)
  [ -e "$src/cache_dict.json" ] || { echo "PREP1267 missing leaf $O/$1/$2 ($src)"; exit 3; }
  mkdir -p $E/$1; [ -e $E/$1/$2 ] || ln -s $src $E/$1/$2
}
link text_encoder TP4_0_SP8_1_mesh4x8_bf16_FSDP
link audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 TP1_0_mesh4x8_fp32
link vision_tower TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1
link vae_decoder_t7_h16_w16_pxdenorm TP1_0_mesh4x8_fp32_c42e2d98bd5de
link transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0 TP4_0_SP8_1_mesh4x8_bf16
V=vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc; L=TP1_0_mesh4x8_fp32_cc8aae6680162
if [ ! -d $E/$V/$L ]; then
  src=$(readlink -f $O/$V/$L)
  [ -e "$src/cache_dict.json" ] || { echo "PREP1267 missing leaf $O/$V/$L"; exit 3; }
  mkdir -p $E/$V; rm -rf $E/$V/$L.new
  nice -n 19 cp -a --reflink=auto $src $E/$V/$L.new
  find $E/$V/$L.new -name '*.lock' -delete
  [ "$(find $src -type f ! -name '*.lock' | wc -l)" = "$(find $E/$V/$L.new -type f | wc -l)" ] || { echo "PREP1267 the copy of $V is short"; exit 3; }
  mv $E/$V/$L.new $E/$V/$L
fi
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1267 broken link under $R/dit_cache"; exit 3; }
if [ ! -d $R/jit ]; then
  rm -rf $R/jit.new
  nice -n 19 cp -a --reflink=auto $Q/t1230/jit $R/jit.new
  nice -n 19 cp -a -n --reflink=auto $Q/t1194/jit-tip/. $R/jit.new/
  mv $R/jit.new $R/jit
fi
[ -s $R/cases.json ] || cp $Q/t1194/cases.json $R/cases.json
/usr/bin/python3 -I - $R/cases.json $R/inputs/ex4-prompt.txt <<'PY'
import hashlib, json, sys
case = json.load(open(sys.argv[1]))["ex4"]
prompt = open(sys.argv[2]).read()
assert case["video_prompt"] == prompt, "the case's prompt is not the CPU run's"
print("PREP1267 prompt", len(prompt), "chars, sha256", hashlib.sha256(prompt.encode()).hexdigest()[:16])
PY
echo "PREP1267 ok: tree $(cat $T/COMMIT | cut -c1-12), leaves $(ls $E | wc -l), kernels $(ls $R/jit/*/kernels 2>/dev/null | wc -l), $(df -h --output=avail /home | tail -1 | tr -d ' ') free on /home"
