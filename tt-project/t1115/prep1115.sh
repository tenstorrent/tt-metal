#!/bin/bash
# prep1115.sh [<commit> [lx]]: task #1115's data folder (CPU only, no device). Idempotent. `lx`: also LightX2V's leaf.
#   tree-<sha12>/   our own copy of the commit's Python tree (git archive of this repository; default: ltx-rt 2c54fa19e0ee)
#   jit/            our own copy (btrfs reflink) of the kernel caches of tasks #1112 (today's commit) and #1007 (ref2va)
#   dit_cache/      links to the converted weights the earlier tasks' caches hold (read only: nothing is written there)
#   fixtures/       the sheets of cases ex2 and ex6 and cases.json (prompt: the 'Generated video:' half, as the
#                   mode matrix's refs cell sends it), copied from task #979's fixtures (same bytes as serving's inputs)
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1115; G=/home/smarton/fasth3/tt-metal
SHA=$(git -C $G rev-parse "${1:-2c54fa19e0ee180289df918657bcdc39161b0286}^{commit}")
mkdir -p $R/tmp $R/out $R/frames $R/fixtures
T=$R/tree-${SHA:0:12}
if [ ! -e $T/COMMIT ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
echo "tree $T: $(cat $T/COMMIT)"
if [ ! -d $R/jit ]; then
  rm -rf $R/jit.new
  nice -n 19 cp -a --reflink=auto /home/smarton/fasth3/data/t1112/jit $R/jit.new
  nice -n 19 cp -an --reflink=auto /home/smarton/fasth3/data/t1007/jit/. $R/jit.new/
  mv $R/jit.new $R/jit
fi
S=/home/smarton/fasth3/data/t1007/dit_cache/minimax-h3; E=$R/dit_cache/minimax-h3; mkdir -p $E
leaf() {  # leaf <name> <sub folder that must hold cache_dict.json or files>
  local src; src=$(readlink -f $S/$1)
  [ -e "$src/$2" ] || { echo "no $2 under $src"; exit 3; }
  [ -e $E/$1 ] || ln -s "$src" $E/$1
}
leaf comfy_pruned_v1tm025_$(stat -Lc %s /home/sulphur/models/v1/v1tm025.safetensors)_resident_adaln TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
leaf comfy_pruned_v1t_$(stat -Lc %s /home/sulphur/models/v1/v1t.safetensors)_resident_adaln TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
leaf text_encoder TP4_0_SP8_1_mesh4x8_bf16_FSDP
leaf vae_decoder_t7_h16_w16_pxdenorm TP1_0_mesh4x8_fp32_c42e2d98bd5de
leaf audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 TP1_0_mesh4x8_fp32
leaf vision_tower TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1
leaf vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44 TP1_0_mesh4x8_fp32_c438824acc5c7
# LightX2V's reference DiT (label lx): its converted weights exist only in the serving cache, which we cannot write.
# A folder of our own with one link per file, named here without reading that cache (the Mystic leaf's names plus
# the time embedder's), and an empty marker of our own, as serving's is: a rebuild could never write there.
LX=transformer_ref_resident_adaln_minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16_e470d3043fb3_x1.0/TP4_0_SP8_1_mesh4x8_bf16
if [ "${2:-}" = lx ] && [ ! -e $E/$LX/cache_dict.json ]; then
  mkdir -p $E/$LX
  for f in $(ls $E/comfy_pruned_v1tm025_*_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/ | grep tensorbin) time_embedder.linear_{1,2}.{bias,weight}.tensorbin; do
    ln -s /home/sulphur/tt_dit_cache/minimax-h3/minimax-h3/$LX/$f $E/$LX/$f
  done
  : > $E/$LX/cache_dict.json
fi
ls -la $E | sed 1d
F=/home/smarton/fasth3/data/t979/fixtures
for ex in ex2 ex6; do mkdir -p $R/fixtures/$ex; [ -e $R/fixtures/$ex/sheet.jpg ] || cp $F/$ex/sheet.jpg $R/fixtures/$ex/sheet.jpg; done
cd $R/tmp && $G/python_env/bin/python -I - <<'PY'
import hashlib, json
F, R = "/home/smarton/fasth3/data/t979/fixtures", "/home/smarton/fasth3/data/t1115/fixtures"
out = {}
for c in json.load(open(f"{F}/cases.json")):
    ex = c["ex"]
    if ex not in ("ex2", "ex6"):
        continue
    sheet = f"{R}/{ex}/sheet.jpg"
    out[ex] = {"sheet": sheet, "sheet_sha256": hashlib.sha256(open(sheet, "rb").read()).hexdigest(),
               "video_prompt": c["video_prompt"], "prompt_sha256": hashlib.sha256(c["video_prompt"].encode()).hexdigest(),
               "chars": len(c["video_prompt"])}
    print(ex, out[ex]["sheet_sha256"][:12], out[ex]["prompt_sha256"][:12], out[ex]["chars"])
json.dump(out, open(f"{R}/cases.json.tmp", "w"), indent=1)
PY
mv $R/fixtures/cases.json.tmp $R/fixtures/cases.json
echo "prep ok"
